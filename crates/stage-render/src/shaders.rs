//! WGSL shaders for Stage's Phase 2 HDR PBR + Atmospheric Vulkan/Metal/DX12 render pipeline:
//! 1. Three-Cascade Directional Sun Shadow Map (`SHADOW_WGSL`)
//! 2. Physical Rayleigh/Mie Sky Dome + Multi-Layer Clouds (`SKY_WGSL`)
//! 3. HDR PBR Terrain + Depth-Shaded Water (`TERRAIN_WGSL`)
//! 4. 64x64 Skinned Articulated Player & Entity Pass (`ENTITY_WGSL`)
//! 5. 3D Camera Spline & Frustum Gizmo Pass (`GIZMO_WGSL`)
//! 6. Bloom Bright-Pass, Separable Blur, HDR Composite, Tonemapper & FXAA 3.11 (`POST_WGSL`)

use bytemuck::{Pod, Zeroable};
use stage_types::TONEMAP_WGSL;

/// Uniform buffer shared by sky, terrain, entity, gizmo, and post passes (16-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct FrameUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    /// World-origin texel-snapped near, middle, and far shadow matrices.
    pub shadow_vp: [[[f32; 4]; 4]; 3],
    /// `xyz = camera_pos`, `w = time_secs`
    pub camera_pos_time: [f32; 4],
    /// `xyz = normalized sun_dir`, `w = time_of_day (0..24)`
    pub sun_dir_tod: [f32; 4],
    /// `rgb = linear sun color`, `w = sun_intensity`
    pub sun_color_intensity: [f32; 4],
    /// `rgb = linear sky zenith`, `w = weather_rain (0..1)`
    pub sky_zenith_rain: [f32; 4],
    /// `rgb = linear sky horizon`, `w = fog_density`
    pub sky_horizon_fog: [f32; 4],
    /// `x = cloud_coverage`, `y = cloud_density`, `z = water_reflection`, `w = water_caustics`
    pub cloud_water: [f32; 4],
    /// `x = atlas_w`, `y = atlas_h`, `z = tile_size`, `w = padding`
    pub atlas_info: [f32; 4],
    /// `x = tile_stride`, `y = cols`, `z = has_normal_map`, `w = has_specular_map`
    pub atlas_grid: [f32; 4],
    /// `x = exposure_ev`, `y = vibrance`, `z = saturation`, `w = contrast`
    pub grade_params: [f32; 4],
    /// `x = bloom_intensity`, `y = tonemapper_id`, `z = fxaa_convert_to_linear (0/1)`, `w = render_dist_blocks`
    pub post_params: [f32; 4],
    /// `xyz = world-space texel sizes`, `w = inverse shadow texture size`
    pub shadow_texel: [f32; 4],
    /// `xy = inverse viewport size`, `zw = projection depth coefficients`
    pub viewport_depth: [f32; 4],
    /// `xyz = camera forward`, `w = orthographic flag`
    pub orthographic_view: [f32; 4],
    /// Streak strength, flare strength, vignette and chromatic aberration.
    pub lens_effects: [f32; 4],
    /// Streak direction in normalized screen units, vanilla mode, texture footprint scale
    /// (below 1 when several samples per pixel already filter the textures).
    pub lens_style: [f32; 4],
    /// Three rows of four per-source light gains, indexed by SceneLight.
    pub light_mix: [[f32; 4]; 3],
    /// `x = wave_height`, `y = wave_choppiness`, `z = wave_speed`, `w = weather_kind` (0=Clear, 1=Rain, 2=Storm, 3=Snow)
    pub wave_weather: [f32; 4],
    /// `x = wind_strength`, `y = wind_direction_rad`, `z = wind_gustiness`, `w = weather_intensity`
    pub wind_params: [f32; 4],
    /// `x = wetness`, `y = puddle_coverage`, `z = rain_ripple_strength`, `w = reserved`
    pub surface_weather: [f32; 4],
}

/// Per-cascade uniforms allow all shadow passes to share one encoder.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct ShadowPassUniforms {
    pub light_vp: [[f32; 4]; 4],
    pub atlas_info: [f32; 4],
    pub atlas_grid: [f32; 4],
}

/// Small uniform for the bloom bright-pass.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct PostBlurUniforms {
    /// `xy` unused, `z = bloom_threshold`, `w = bloom_knee`
    pub params: [f32; 4],
}

const FRAME_UNIFORMS_WGSL: &str = r#"
struct FrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    shadow_vp: array<mat4x4<f32>, 3>,
    camera_pos_time: vec4<f32>,
    sun_dir_tod: vec4<f32>,
    sun_color_intensity: vec4<f32>,
    sky_zenith_rain: vec4<f32>,
    sky_horizon_fog: vec4<f32>,
    cloud_water: vec4<f32>,
    atlas_info: vec4<f32>,
    atlas_grid: vec4<f32>,
    grade_params: vec4<f32>,
    post_params: vec4<f32>,
    shadow_texel: vec4<f32>,
    viewport_depth: vec4<f32>,
    orthographic_view: vec4<f32>,
    lens_effects: vec4<f32>,
    lens_style: vec4<f32>,
    light_mix: array<vec4<f32>, 3>,
    wave_weather: vec4<f32>,
    wind_params: vec4<f32>,
    surface_weather: vec4<f32>,
};
"#;

const VANILLA_WGSL: &str = r#"
fn vanilla_light(normal: vec3<f32>, sky: f32, block: f32) -> f32 {
    let daylight = mix(0.18, 1.0, smoothstep(-0.15, 0.13, frame.sun_dir_tod.y));
    let brightness = max(block, sky * daylight);
    let face = dot(abs(normal), vec3<f32>(0.6, select(0.5, 1.0, normal.y >= 0.0), 0.8));
    return pow((0.07 + 0.93 * brightness) * face, 2.2);
}

fn vanilla_fog(color: vec3<f32>, world_pos: vec3<f32>) -> vec3<f32> {
    let distance = length(world_pos - frame.camera_pos_time.xyz);
    let reach = max(48.0, frame.post_params.w);
    return mix(color, frame.sky_horizon_fog.rgb, smoothstep(reach * 0.74, reach, distance));
}
"#;

const CSM_SAMPLER_WGSL: &str = r#"
fn sample_csm_shadow(world_pos: vec3<f32>, normal: vec3<f32>, sun_dir: vec3<f32>) -> f32 {
    if (sun_dir.y <= -0.08) { return 1.0; }

    let ndl = max(dot(normal, sun_dir), 0.0);
    var visibility = 0.0;
    var weight_left = 1.0;
    for (var layer = 0; layer < 3; layer += 1) {
        let light_vp = frame.shadow_vp[layer];
        let ndc = (light_vp * vec4<f32>(world_pos, 1.0)).xyz;
        let edge = max(abs(ndc.x), abs(ndc.y));
        let xy_weight = 1.0 - smoothstep(0.78, 0.98, edge);
        let z_weight = smoothstep(0.0, 0.025, min(ndc.z, 1.0 - ndc.z));
        let weight = weight_left * xy_weight * z_weight;
        if (weight <= 0.0) { continue; }

        let normal_bias = frame.shadow_texel[layer] * (0.50 + (1.0 - ndl) * 0.95);
        let biased = (light_vp * vec4<f32>(world_pos + normal * normal_bias, 1.0)).xyz;
        let uv = biased.xy * vec2<f32>(0.5, -0.5) + 0.5;
        let depth_ref = clamp(biased.z - 0.00014, 0.0, 1.0);
        let step_uv = frame.shadow_texel.w * 1.2;
        // A fixed tent kernel in shadow-map space avoids screen-space noise crawling.
        var sum = 0.0;
        for (var y = -1; y <= 1; y += 1) {
            for (var x = -1; x <= 1; x += 1) {
                let offset = vec2<f32>(f32(x), f32(y)) * step_uv;
                let tap_weight = f32((2 - abs(x)) * (2 - abs(y)));
                sum += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + offset, layer, depth_ref) * tap_weight;
            }
        }
        visibility += weight * sum / 16.0;
        weight_left -= weight;
        if (weight_left <= 0.0) { break; }
    }
    return visibility + weight_left;
}
"#;

pub fn shadow_wgsl() -> String {
    r#"
struct ShadowPassUniforms {
    light_vp: mat4x4<f32>,
    atlas_info: vec4<f32>,
    atlas_grid: vec4<f32>,
};

@group(0) @binding(0) var<uniform> pass_u: ShadowPassUniforms;
@group(1) @binding(0) var atlas_albedo: texture_2d<f32>;
@group(1) @binding(1) var atlas_sampler: sampler;

struct TerrainVsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal_ao_light: u32,
    @location(2) uv_tile: vec3<f32>,
    @location(3) tint_emissive: u32,
};

struct ShadowVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv_tile: vec3<f32>,
};

@vertex
fn vs_shadow(in: TerrainVsIn) -> ShadowVsOut {
    var out: ShadowVsOut;
    out.clip_pos = pass_u.light_vp * vec4<f32>(in.pos, 1.0);
    out.uv_tile = in.uv_tile;
    return out;
}

@fragment
fn fs_shadow_cutout(in: ShadowVsOut) {
    let atlas_w = max(pass_u.atlas_info.x, 1.0);
    let atlas_h = max(pass_u.atlas_info.y, 1.0);
    let tile_size = max(pass_u.atlas_info.z, 1.0);
    let padding = pass_u.atlas_info.w;
    let stride = max(pass_u.atlas_grid.x, 1.0);
    let cols = max(pass_u.atlas_grid.y, 1.0);

    let tile_idx = u32(max(round(in.uv_tile.z), 0.0));
    let col = f32(tile_idx % u32(cols));
    let row = f32(tile_idx / u32(cols));
    let local_uv = fract(in.uv_tile.xy);
    let inset = 0.25;
    let px = col * stride + padding + inset + local_uv.x * max(tile_size - 2.0 * inset, 0.5);
    let py = row * stride + padding + inset + local_uv.y * max(tile_size - 2.0 * inset, 0.5);
    let atlas_uv = vec2<f32>(px / atlas_w, py / atlas_h);
    let scale = vec2<f32>(tile_size / atlas_w, tile_size / atlas_h);
    let texel = textureSampleGrad(atlas_albedo, atlas_sampler, atlas_uv, dpdx(in.uv_tile.xy) * scale, dpdy(in.uv_tile.xy) * scale);
    if (texel.a < 0.45) {
        discard;
    }
}
"#
    .to_string()
}

pub fn entity_shadow_wgsl() -> String {
    r#"
struct ShadowPassUniforms {
    light_vp: mat4x4<f32>,
    atlas_info: vec4<f32>,
    atlas_grid: vec4<f32>,
};

@group(0) @binding(0) var<uniform> pass_u: ShadowPassUniforms;
@group(1) @binding(0) var player_skins: texture_2d_array<f32>;
@group(1) @binding(1) var skin_sampler: sampler;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) skin_layer: u32,
};

@vertex
fn vs_entity_shadow(
    @location(0) pos: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(4) skin_layer: u32,
) -> VsOut {
    var out: VsOut;
    out.clip_pos = pass_u.light_vp * vec4<f32>(pos, 1.0);
    out.uv = uv;
    out.skin_layer = skin_layer;
    return out;
}

@fragment
fn fs_entity_shadow(in: VsOut) {
    let is_skinned = in.skin_layer != 0xFFFFFFFFu;
    let layer = i32(select(0u, in.skin_layer, is_skinned));
    let alpha = textureSampleLevel(player_skins, skin_sampler, in.uv, layer, 0.0).a;
    if (is_skinned && alpha < 0.12) {
        discard;
    }
}
"#
    .to_string()
}

pub fn sky_wgsl() -> String {
    format!(
        r#"{FRAME_UNIFORMS_WGSL}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;

struct SkyVsOut {{
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
}};

@vertex
fn vs_sky(@builtin(vertex_index) vid: u32) -> SkyVsOut {{
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let p = positions[vid];
    var out: SkyVsOut;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.ndc = p;
    return out;
}}

fn hash21(p_in: vec2<f32>) -> f32 {{
    var p = fract(p_in * vec2<f32>(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}}

fn value_noise(p: vec2<f32>) -> f32 {{
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}}

fn fbm_clouds(p_in: vec2<f32>) -> f32 {{
    var p = p_in;
    var val = 0.0;
    var amp = 0.52;
    for (var i = 0; i < 5; i = i + 1) {{
        val += amp * value_noise(p);
        p = p * 2.04 + vec2<f32>(13.7, 7.3);
        amp *= 0.48;
    }}
    return val;
}}

@fragment
fn fs_sky(in: SkyVsOut) -> @location(0) vec4<f32> {{
    let world_far = frame.inv_view_proj * vec4<f32>(in.ndc, 0.0, 1.0);
    let world_near = frame.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let ray_dir = normalize(world_far.xyz / world_far.w - world_near.xyz / world_near.w);

    let sun_dir = normalize(frame.sun_dir_tod.xyz);
    let rain = clamp(frame.sky_zenith_rain.w, 0.0, 1.0);
    let zenith = frame.sky_zenith_rain.rgb;
    let horizon = frame.sky_horizon_fog.rgb;
    let sun_col = frame.sun_color_intensity.rgb;

    if (frame.lens_style.z > 0.5) {{
        let light_dir = select(-sun_dir, sun_dir, sun_dir.y >= -0.02);
        let reference = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(light_dir.y) > 0.95);
        let right = normalize(cross(light_dir, reference));
        let up = cross(right, light_dir);
        let square = max(abs(dot(ray_dir, right)), abs(dot(ray_dir, up)));
        let disk = (1.0 - smoothstep(0.036, 0.041, square)) * step(0.0, dot(ray_dir, light_dir));
        let sun_moon = select(vec3<f32>(0.66, 0.73, 0.88), vec3<f32>(1.0, 0.92, 0.70), sun_dir.y >= -0.02);
        let sky_gradient = mix(horizon, zenith, smoothstep(-0.08, 0.55, ray_dir.y));
        var sky = mix(sky_gradient, sun_moon, disk * (1.0 - rain * 0.85));
        if ((192.0 - frame.camera_pos_time.y) * ray_dir.y > 0.0 && abs(ray_dir.y) > 0.025 && frame.cloud_water.x > 0.02) {{
            let ray_length = abs(192.0 - frame.camera_pos_time.y) / abs(ray_dir.y);
            let wind = vec2<f32>(frame.camera_pos_time.w * 0.85, 0.0);
            let cell = floor((frame.camera_pos_time.xz + ray_dir.xz * ray_length + wind) / 12.0);
            let mask = step(0.82 - frame.cloud_water.x * 0.58, value_noise(cell / 6.0));
            let coverage = mask * (1.0 - smoothstep(280.0, 900.0, ray_length)) * (0.66 - rain * 0.35);
            let daylight = smoothstep(-0.12, 0.12, sun_dir.y);
            sky = mix(sky, mix(vec3<f32>(0.12, 0.14, 0.21), vec3<f32>(0.79, 0.83, 0.9), daylight), coverage);
        }}
        return vec4<f32>(sky, 1.0);
    }}

    // Two-band Rayleigh atmospheric gradient (horizon haze -> mid-sky -> deep zenith)
    let up_elev = clamp(ray_dir.y, 0.0, 1.0);
    let mid_sky = mix(horizon, zenith, 0.42);
    var sky = mix(horizon, mid_sky, smoothstep(0.0, 0.24, up_elev));
    sky = mix(sky, zenith, pow(up_elev, 0.62));

    // Warm anti-solar & golden horizon belt when sun is low
    let golden = smoothstep(0.38, -0.04, sun_dir.y) * smoothstep(-0.22, -0.02, sun_dir.y);
    let horizon_band = exp(-abs(ray_dir.y) * 9.5);
    sky += vec3<f32>(0.95, 0.34, 0.10) * horizon_band * golden * 0.55 * (1.0 - rain * 0.8);

    // Subtle ground hemisphere gradient below horizon
    if (ray_dir.y < 0.0) {{
        let down_t = clamp(-ray_dir.y * 3.8, 0.0, 1.0);
        let ground = mix(horizon * 0.86, zenith * 0.14, down_t);
        sky = mix(sky, ground, smoothstep(0.0, 0.18, -ray_dir.y));
    }}

    // Mie forward-scattering solar aureole & crisp HDR sun disc
    let sun_cos = dot(ray_dir, sun_dir);
    let sun_vis = smoothstep(-0.14, 0.10, sun_dir.y);
    let mie_wide = pow(max(sun_cos, 0.0), 5.0) * 0.36;
    let mie_corona = pow(max(sun_cos, 0.0), 48.0) * 1.10;
    sky += sun_col * (mie_wide + mie_corona) * sun_vis * (1.0 - rain * 0.82);

    let sun_disc = smoothstep(0.9984, 0.9994, sun_cos);
    sky += sun_col * sun_disc * 9.5 * sun_vis * (1.0 - rain * 0.94);

    // Moon Disc + Twinkling Night Stars
    let night_factor = smoothstep(0.14, -0.18, sun_dir.y);
    if (night_factor > 0.01 && ray_dir.y > 0.0) {{
        let moon_cos = dot(ray_dir, -sun_dir);
        let moon_disc = smoothstep(0.9986, 0.9994, moon_cos);
        let moon_halo = pow(max(moon_cos, 0.0), 26.0) * 0.24;
        sky += vec3<f32>(0.72, 0.85, 1.08) * (moon_disc * 3.0 + moon_halo) * night_factor * (1.0 - rain * 0.85);

        let star_uv = floor((ray_dir.xz / (ray_dir.y + 0.18)) * 125.0);
        let star_rnd = hash21(star_uv);
        if (star_rnd > 0.9915) {{
            let twinkle = 0.65 + 0.35 * sin(frame.camera_pos_time.w * 2.2 + star_rnd * 900.0);
            let star_bright = (star_rnd - 0.9915) / 0.0085;
            sky += vec3<f32>(0.86, 0.93, 1.12) * star_bright * twinkle * 1.9 * night_factor * smoothstep(0.02, 0.22, ray_dir.y) * (1.0 - rain);
        }}
    }}

    // Multi-layer Animated Volumetric-Style Clouds (High Cirrus + Lower Cumulus Deck with Silver-Lining)
    let cloud_cov = clamp(frame.cloud_water.x, 0.0, 1.0);
    let cloud_dens = clamp(frame.cloud_water.y, 0.0, 1.0);
    if (ray_dir.y > 0.02 && cloud_cov > 0.02 && cloud_dens > 0.02) {{
        let horizon_fade = smoothstep(0.02, 0.20, ray_dir.y);

        // Layer 1: High wispy cirrus streaks
        let t_cirrus = 420.0 / ray_dir.y;
        let wind_hi = vec2<f32>(frame.camera_pos_time.w * 5.0, frame.camera_pos_time.w * 1.8);
        let cirrus_p = (frame.camera_pos_time.xz * 0.05 + ray_dir.xz * t_cirrus + wind_hi) * vec2<f32>(0.0018, 0.0042);
        let cirrus_n = fbm_clouds(cirrus_p);
        let cirrus_mask = smoothstep(0.56, 0.82, cirrus_n) * cloud_cov * 0.36 * horizon_fade;
        let cirrus_col = mix(horizon * 1.15, sun_col * 1.25, 0.35 * sun_vis);
        sky = mix(sky, cirrus_col, cirrus_mask);

        // Layer 2: Sculpted cumulus deck with directional self-shadowing & Mie silver-lining
        let t_cumulus = 195.0 / ray_dir.y;
        let wind_lo = vec2<f32>(frame.camera_pos_time.w * 2.8, frame.camera_pos_time.w * 0.9);
        let cpos = (frame.camera_pos_time.xz * 0.10 + ray_dir.xz * t_cumulus + wind_lo) * 0.0042;
        let n_main = fbm_clouds(cpos);
        let n_sun = fbm_clouds(cpos + sun_dir.xz * 0.075);

        let threshold = mix(0.76, 0.25, cloud_cov);
        let mask = smoothstep(threshold, threshold + 0.20, n_main);
        let alpha = mask * cloud_dens * horizon_fade * 0.94;

        let lit = clamp(0.56 + (n_main - n_sun) * 2.2, 0.22, 1.32);
        let c_shadow = mix(zenith * 0.42 + vec3<f32>(0.05, 0.08, 0.14), horizon * 0.78, 0.48);
        let c_lit = mix(vec3<f32>(0.96, 0.98, 1.02), sun_col * 1.42, 0.50 * sun_vis + 0.12);
        let silver_rim = pow(max(sun_cos, 0.0), 10.0) * 0.72 * sun_vis * (1.0 - mask * 0.55);
        let cloud_rgb = mix(c_shadow, c_lit, lit * (1.0 - rain * 0.45)) + sun_col * silver_rim;
        sky = mix(sky, cloud_rgb, alpha);
    }}

    return vec4<f32>(max(sky, vec3<f32>(0.0)), 1.0);
}}
"#
    )
}

fn scene_lighting_wgsl(ray_tracing: bool) -> &'static str {
    if ray_tracing {
        r#"
@group(0) @binding(3) var ray_mask: texture_2d<f32>;

fn ray_visibility(clip: vec4<f32>) -> vec2<f32> {
    let traced = textureLoad(ray_mask, vec2<i32>(clip.xy) / 2, 0);
    // At depth discontinuities the half-resolution sample might belong to a
    // different surface. Weight its contribution by the receiver depth.
    let error = abs(traced.z - clip.z);
    let tolerance = max(0.000002, clip.z * 0.045);
    let weight = traced.w * (1.0 - smoothstep(tolerance * 0.35, tolerance, error));
    return mix(vec2<f32>(1.0), traced.xy, weight);
}
fn scene_shadow(pos: vec3<f32>, normal: vec3<f32>, direction: vec3<f32>, clip: vec4<f32>) -> f32 {
    return min(sample_csm_shadow(pos, normal, direction), ray_visibility(clip).x);
}
fn contact_light(clip: vec4<f32>) -> f32 { return ray_visibility(clip).y; }
"#
    } else {
        r#"
fn scene_shadow(pos: vec3<f32>, normal: vec3<f32>, direction: vec3<f32>, clip: vec4<f32>) -> f32 {
    return sample_csm_shadow(pos, normal, direction);
}
fn contact_light(clip: vec4<f32>) -> f32 { return 1.0; }
"#
    }
}

pub fn ray_mask_wgsl() -> String {
    format!("{FRAME_UNIFORMS_WGSL}{}", include_str!("ray_lighting.wgsl"))
}

pub fn terrain_wgsl(ray_tracing: bool) -> String {
    let scene_lighting = scene_lighting_wgsl(ray_tracing);
    format!(
        r#"{FRAME_UNIFORMS_WGSL}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var shadow_tex: texture_depth_2d_array;
@group(0) @binding(2) var shadow_samp: sampler_comparison;

@group(1) @binding(0) var atlas_albedo: texture_2d<f32>;
@group(1) @binding(1) var atlas_sampler: sampler;
@group(1) @binding(2) var atlas_normal: texture_2d<f32>;
@group(1) @binding(3) var atlas_specular: texture_2d<f32>;

{CSM_SAMPLER_WGSL}
{scene_lighting}
{VANILLA_WGSL}

@group(2) @binding(0) var scene_depth: texture_depth_2d;

struct TerrainVsIn {{
    @location(0) pos: vec3<f32>,
    @location(1) normal_ao_light: u32,
    @location(2) uv_tile: vec3<f32>,
    @location(3) tint_emissive: u32,
}};

struct TerrainVsOut {{
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv_tile: vec3<f32>,
    @location(3) tint_rgb: vec3<f32>,
    @location(4) ao_sky_block_emissive: vec4<f32>,
    @location(5) @interpolate(flat) flags: u32,
}};

fn decode_normal(normal_id: u32) -> vec3<f32> {{
    switch normal_id {{
        case 0u: {{ return vec3<f32>( 0.0,  1.0,  0.0); }}
        case 1u: {{ return vec3<f32>( 0.0, -1.0,  0.0); }}
        case 2u: {{ return vec3<f32>( 1.0,  0.0,  0.0); }}
        case 3u: {{ return vec3<f32>(-1.0,  0.0,  0.0); }}
        case 4u: {{ return vec3<f32>( 0.0,  0.0,  1.0); }}
        case 5u: {{ return vec3<f32>( 0.0,  0.0, -1.0); }}
        default: {{ return vec3<f32>( 0.0,  1.0,  0.0); }}
    }}
}}

fn light_gain(source: u32) -> f32 {{
    let index = min(source, 11u);
    return frame.light_mix[index / 4u][index % 4u];
}}

@vertex
fn vs_terrain(in: TerrainVsIn) -> TerrainVsOut {{
    let normal_id = in.normal_ao_light & 7u;
    let ao = f32((in.normal_ao_light >> 8u) & 255u) / 255.0;
    let baked_source = (in.normal_ao_light >> 28u) & 15u;
    let block_light = f32((in.normal_ao_light >> 16u) & 15u) / 15.0 * sqrt(light_gain(baked_source));
    let sky_light = f32((in.normal_ao_light >> 20u) & 15u) / 15.0;
    let flags = (in.normal_ao_light >> 24u) & 255u;

    let r = f32(in.tint_emissive & 255u) / 255.0;
    let g = f32((in.tint_emissive >> 8u) & 255u) / 255.0;
    let b = f32((in.tint_emissive >> 16u) & 255u) / 255.0;
    let emitter = (in.normal_ao_light >> 4u) & 15u;
    let emissive = f32((in.tint_emissive >> 24u) & 255u) / 255.0 * light_gain(emitter);

    var wpos = in.pos;
    let t = frame.camera_pos_time.w;
    if ((flags & 2u) != 0u) {{
        let wind_str = max(frame.wind_params.x, 0.0);
        let wind_dir = vec2<f32>(sin(frame.wind_params.y), -cos(frame.wind_params.y));
        let gustiness = max(frame.wind_params.z, 0.0);
        let phase = wpos.x * 0.45 + wpos.z * 0.38 + wpos.y * 0.25;
        let gust = 1.0 + gustiness * 0.65 * sin(t * 1.1 + wpos.x * 0.08 + wpos.z * 0.06);
        let sway = (sin(t * (1.8 + wind_str * 1.4) + phase) * 0.65 + cos(t * 1.35 + phase * 1.3) * 0.35)
                 * (0.018 + wind_str * 0.065) * gust;
        wpos.x += wind_dir.x * sway + sin(t * 2.1 + phase) * 0.015 * wind_str;
        wpos.z += wind_dir.y * sway + cos(t * 1.7 + phase * 1.2) * 0.015 * wind_str;
    }}
    var out: TerrainVsOut;
    out.clip_pos = frame.view_proj * vec4<f32>(wpos, 1.0);
    out.world_pos = wpos;
    out.normal = decode_normal(normal_id);
    out.uv_tile = in.uv_tile;
    out.tint_rgb = pow(vec3<f32>(r, g, b), vec3<f32>(2.2));
    out.ao_sky_block_emissive = vec4<f32>(ao, sky_light, block_light, emissive);
    out.flags = flags;
    return out;
}}

struct AtlasUvGrad {{
    uv: vec2<f32>,
    dx: vec2<f32>,
    dy: vec2<f32>,
}};

fn compute_atlas_uv_and_grad(uv_tile: vec3<f32>) -> AtlasUvGrad {{
    let atlas_w = max(frame.atlas_info.x, 1.0);
    let atlas_h = max(frame.atlas_info.y, 1.0);
    let tile_size = max(frame.atlas_info.z, 1.0);
    let padding = frame.atlas_info.w;
    let stride = max(frame.atlas_grid.x, 1.0);
    let cols = max(frame.atlas_grid.y, 1.0);

    let tile_idx = u32(max(round(uv_tile.z), 0.0));
    let col = f32(tile_idx % u32(cols));
    let row = f32(tile_idx / u32(cols));

    let local_uv = fract(uv_tile.xy);
    // Crisp anti-aliased pixel-art magnification up close, seamlessly blending into
    // hardware 8x anisotropic trilinear mipmapping at mid/far distances.
    let footprint = frame.lens_style.w;
    let fw_uv = fwidth(uv_tile.xy) * tile_size * footprint;
    let texel_coord = local_uv * tile_size;
    let f_tex = fract(texel_coord);
    let sharp_f = clamp((f_tex - vec2<f32>(0.5)) / max(fw_uv, vec2<f32>(0.02)) + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));
    let crisp_uv = (floor(texel_coord) + sharp_f) / tile_size;
    let mag_blend = smoothstep(0.95, 0.35, max(fw_uv.x, fw_uv.y));
    let final_local = mix(local_uv, crisp_uv, mag_blend);

    let inset = 0.25;
    let px = col * stride + padding + inset + final_local.x * max(tile_size - 2.0 * inset, 0.5);
    let py = row * stride + padding + inset + final_local.y * max(tile_size - 2.0 * inset, 0.5);
    let atlas_uv = vec2<f32>(px / atlas_w, py / atlas_h);
    let scale = vec2<f32>(tile_size / atlas_w, tile_size / atlas_h);

    // Clamp gradient length so trilinear + 8x anisotropic filtering stay strictly within the padded tile
    let max_grad = (tile_size * 0.45) / max(atlas_w, atlas_h);
    var dx = dpdx(uv_tile.xy) * scale * footprint;
    var dy = dpdy(uv_tile.xy) * scale * footprint;
    let ldx = length(dx);
    let ldy = length(dy);
    if (ldx > max_grad) {{ dx = dx * (max_grad / ldx); }}
    if (ldy > max_grad) {{ dy = dy * (max_grad / ldy); }}

    var res: AtlasUvGrad;
    res.uv = atlas_uv;
    res.dx = dx;
    res.dy = dy;
    return res;
}}

fn apply_atmospheric_fog(color: vec3<f32>, world_pos: vec3<f32>) -> vec3<f32> {{
    let cam = frame.camera_pos_time.xyz;
    let rel = world_pos - cam;
    let dist = length(rel);
    let view_dir = rel / max(dist, 0.001);
    let sun_dir = normalize(frame.sun_dir_tod.xyz);

    let render_dist = max(frame.post_params.w, 64.0);
    let fog_density = max(frame.sky_horizon_fog.w, 0.01);
    let dist_norm = dist / render_dist;

    // Clean atmospheric aerial perspective + gentle low-valley mist
    let height_mist = exp(-max(world_pos.y - 52.0, 0.0) * 0.022) * 0.25;
    let fog_amount = 1.0 - exp(-pow(dist_norm * (1.15 + fog_density * 1.85), 1.85) - dist * 0.00032 * fog_density * (1.0 + height_mist));
    let fog_factor = clamp(fog_amount, 0.0, 0.94);

    let sun_vis = smoothstep(-0.12, 0.12, sun_dir.y);
    let sun_scatter = pow(max(dot(view_dir, sun_dir), 0.0), 5.0) * 0.36 * sun_vis * (1.0 - frame.sky_zenith_rain.w * 0.75);
    let fog_col = mix(frame.sky_horizon_fog.rgb, frame.sky_zenith_rain.rgb, clamp(view_dir.y * 0.65, 0.0, 0.55))
                + frame.sun_color_intensity.rgb * sun_scatter;
    return mix(color, fog_col, fog_factor);
}}

fn shade_solid(in: TerrainVsOut, is_cutout: bool) -> vec4<f32> {{
    let uvg = compute_atlas_uv_and_grad(in.uv_tile);
    let tex_albedo = textureSampleGrad(atlas_albedo, atlas_sampler, uvg.uv, uvg.dx, uvg.dy);

    if (is_cutout && tex_albedo.a < 0.48) {{
        discard;
    }}

    let is_lod = (in.flags & 4u) != 0u;
    let is_foliage = (in.flags & 2u) != 0u;
    let base_albedo_raw = select(tex_albedo.rgb * in.tint_rgb, in.tint_rgb, is_lod);

    let n = normalize(in.normal);
    if (frame.lens_style.z > 0.5) {{
        let light = vanilla_light(n, in.ao_sky_block_emissive.y, in.ao_sky_block_emissive.z);
        let ao = mix(0.55, 1.0, in.ao_sky_block_emissive.x) * contact_light(in.clip_pos);
        let color = base_albedo_raw * max(light * ao, in.ao_sky_block_emissive.w);
        return vec4<f32>(vanilla_fog(color, in.world_pos), 1.0);
    }}
    let tex_spec = textureSampleGrad(atlas_specular, atlas_sampler, uvg.uv, uvg.dx, uvg.dy);
    let sun_dir = normalize(frame.sun_dir_tod.xyz);
    let sun_vis = smoothstep(-0.08, 0.12, sun_dir.y);
    let rain = clamp(frame.sky_zenith_rain.w, 0.0, 1.0);

    let ao = mix(0.24, 1.0, in.ao_sky_block_emissive.x);
    let contact = contact_light(in.clip_pos);
    let sky_light = in.ao_sky_block_emissive.y;
    let block_light = in.ao_sky_block_emissive.z;
    let emissive = in.ao_sky_block_emissive.w;

    // Weather wetness darkening, rain puddles, and animated raindrop ripple rings on top faces
    let wetness = clamp(max(frame.surface_weather.x, rain * 0.85), 0.0, 1.0);
    let puddle_cov = clamp(frame.surface_weather.y, 0.0, 1.0);
    let ripple_str = clamp(frame.surface_weather.z, 0.0, 1.0);
    let up_facing = smoothstep(0.65, 0.95, n.y);
    let sky_exposed = smoothstep(0.35, 0.85, sky_light);
    let wet_mask = wetness * up_facing * sky_exposed;
    let puddle_noise = sin(in.world_pos.x * 0.37 + sin(in.world_pos.z * 0.29) * 1.5)
                     * cos(in.world_pos.z * 0.41 + cos(in.world_pos.x * 0.23) * 1.2) * 0.5 + 0.5;
    let puddle_mask = smoothstep(1.0 - puddle_cov * 0.85, 1.0 - puddle_cov * 0.25 + 0.05, puddle_noise)
                    * wet_mask * select(0.0, 1.0, !is_foliage && puddle_cov > 0.01);
    let base_albedo = base_albedo_raw * mix(1.0, 0.62, wet_mask * 0.72 + puddle_mask * 0.28);

    var surf_n = n;
    if (puddle_mask > 0.05 && ripple_str > 0.01) {{
        let t = frame.camera_pos_time.w;
        let cell = floor(in.world_pos.xz * 1.35);
        let local = fract(in.world_pos.xz * 1.35) - 0.5;
        let seed = fract(sin(dot(cell, vec2<f32>(127.1, 311.7))) * 43758.5453);
        let age = fract(t * 1.15 + seed);
        let dist = length(local);
        let ring_r = age * 0.46;
        let ring = sin((dist - ring_r) * 52.0) * exp(-abs(dist - ring_r) * 24.0) * (1.0 - age);
        let dir = local / max(dist, 0.001);
        surf_n = normalize(n + vec3<f32>(dir.x, 0.0, dir.y) * ring * ripple_str * puddle_mask * 0.28);
    }}

    let shadow = scene_shadow(in.world_pos, n, sun_dir, in.clip_pos);
    let ndl = max(dot(surf_n, sun_dir), 0.0);
    let direct_sun = frame.sun_color_intensity.rgb * frame.sun_color_intensity.w * ndl * shadow * sun_vis * (1.0 - rain * 0.60);

    // Foliage subsurface translucent backlighting (BSL/Complementary warmth through leaves & grass!)
    let view_dir = select(normalize(frame.camera_pos_time.xyz - in.world_pos),
                          -frame.orthographic_view.xyz, frame.orthographic_view.w > 0.5);
    var sss = vec3<f32>(0.0);
    if (is_foliage) {{
        let back_dot = pow(max(dot(-view_dir, sun_dir), 0.0), 3.0);
        let wrap = max(dot(n, sun_dir) * 0.5 + 0.5, 0.2);
        sss = base_albedo * frame.sun_color_intensity.rgb * (0.28 * wrap + 0.65 * back_dot) * (0.35 + 0.65 * shadow) * sun_vis * (1.0 - rain * 0.6);
    }}

    // Crisp PBR specular highlight (LabPBR smoothness + wet rain sheen + puddle gloss)
    let half_v = normalize(sun_dir + view_dir);
    let smoothness = select(0.16, tex_spec.r, frame.atlas_grid.w > 0.5);
    let wet_smooth = mix(smoothness, max(smoothness, 0.92), clamp(wet_mask * 0.65 + puddle_mask * 0.85, 0.0, 1.0));
    let spec_pow = mix(14.0, 160.0, wet_smooth);
    let spec_strength = mix(0.035, 0.48, wet_smooth);
    let spec = pow(max(dot(surf_n, half_v), 0.0), spec_pow) * spec_strength * shadow * sun_vis * ndl;

    // Glossy puddle sky reflection
    var puddle_refl = vec3<f32>(0.0);
    if (puddle_mask > 0.01) {{
        let rdir = reflect(-view_dir, surf_n);
        let sky_r = mix(frame.sky_horizon_fog.rgb, frame.sky_zenith_rain.rgb, pow(clamp(rdir.y, 0.0, 1.0), 0.55));
        let ndv = clamp(dot(surf_n, view_dir), 0.0, 1.0);
        let pf = 0.04 + 0.88 * pow(1.0 - ndv, 4.0);
        puddle_refl = sky_r * pf * puddle_mask * (0.35 + 0.65 * sky_light);
    }}

    // BSL/Complementary Hemisphere Ambient: cool azure sky fill in shadows + warm subtle ground bounce
    let hemi = n.y * 0.5 + 0.5;
    let cool_sky_fill = mix(frame.sky_zenith_rain.rgb * 1.15, frame.sky_horizon_fog.rgb * 0.85, 0.38)
                      * vec3<f32>(0.84, 0.96, 1.18);
    let warm_bounce = frame.sky_horizon_fog.rgb * 0.22 + frame.sun_color_intensity.rgb * (0.055 * sun_vis);
    let night_floor = vec3<f32>(0.022, 0.034, 0.064);
    let sky_scale = mix(0.28, 1.0, sky_light * sky_light * 0.4 + sky_light * 0.6);
    let hemi_ambient = (mix(warm_bounce, cool_sky_fill, hemi) * sky_scale + night_floor) * ao;

    // Warm Torch/Lantern Block Light + HDR Emissive Glow (> 1.0 linear HDR for bloom)
    let bl_curve = block_light * block_light;
    let source = in.flags >> 4u;
    let cool_light = source == 2u || source == 4u || source == 5u || source == 10u;
    let local_tint = select(vec3<f32>(1.28, 0.68, 0.26), vec3<f32>(0.62, 0.93, 1.24), cool_light);
    let warm_block_light = local_tint * bl_curve * 1.25 * mix(0.55, 1.0, ao);
    let texel_glow = smoothstep(0.16, 0.7, max(base_albedo.r, max(base_albedo.g, base_albedo.b)));
    let emissive_hdr = base_albedo * (emissive * 3.8) + local_tint * (texel_glow * emissive * 0.55);

    var lit = base_albedo * (direct_sun + hemi_ambient * contact + warm_block_light)
            + sss
            + frame.sun_color_intensity.rgb * spec
            + puddle_refl
            + emissive_hdr;

    lit = apply_atmospheric_fog(lit, in.world_pos);
    return vec4<f32>(max(lit, vec3<f32>(0.0)), 1.0);
}}

@fragment
fn fs_opaque(in: TerrainVsOut) -> @location(0) vec4<f32> {{
    return shade_solid(in, false);
}}

@fragment
fn fs_cutout(in: TerrainVsOut) -> @location(0) vec4<f32> {{
    return shade_solid(in, true);
}}

@fragment
fn fs_depth_cutout(in: TerrainVsOut) {{
    let uvg = compute_atlas_uv_and_grad(in.uv_tile);
    if textureSampleGrad(atlas_albedo, atlas_sampler, uvg.uv, uvg.dx, uvg.dy).a < 0.48 {{
        discard;
    }}
}}

// Filter each wave by its screen footprint so fine ripples fade before they alias.
fn ripple_slope(wave: vec2<f32>, phase: f32, footprint: vec2<f32>) -> vec2<f32> {{
    let band = 1.0 - smoothstep(0.45, 2.4, dot(abs(wave), footprint));
    return cos(phase) * band * wave;
}}

@fragment
fn fs_translucent(in: TerrainVsOut) -> @location(0) vec4<f32> {{
    let uvg = compute_atlas_uv_and_grad(in.uv_tile);
    let wp = in.world_pos.xz;
    let footprint = fwidth(wp);
    let is_water = (in.flags & 1u) != 0u;
    let sun_dir = normalize(frame.sun_dir_tod.xyz);
    let sun_vis = smoothstep(-0.08, 0.12, sun_dir.y);
    let to_eye = frame.camera_pos_time.xyz - in.world_pos;
    let view_dir = select(normalize(to_eye), -frame.orthographic_view.xyz, frame.orthographic_view.w > 0.5);
    let t = frame.camera_pos_time.w;

    if (frame.lens_style.z > 0.5) {{
        let texel = textureSampleGrad(atlas_albedo, atlas_sampler, uvg.uv, uvg.dx, uvg.dy);
        let n = normalize(in.normal);
        let light = vanilla_light(n, in.ao_sky_block_emissive.y, in.ao_sky_block_emissive.z);
        let base = select(texel.rgb * in.tint_rgb, vec3<f32>(0.035, 0.18, 0.55) * mix(vec3<f32>(1.0), in.tint_rgb, 0.35), is_water);
        return vec4<f32>(vanilla_fog(base * light, in.world_pos), select(texel.a, 0.64, is_water));
    }}

    if (is_water) {{
        let base_normal = normalize(in.normal);
        let wave_h = max(frame.wave_weather.x, 0.0);
        let wave_chop = max(frame.wave_weather.y, 0.0);
        let wave_spd = max(frame.wave_weather.z, 0.0);
        let wt = t * wave_spd;
        let wave_amp = wave_h * (0.75 + wave_chop * 0.85);
        let wave_a = vec2<f32>(1.05, 0.42);
        let wave_b = vec2<f32>(-0.58, 1.48);
        let wave_c = vec2<f32>(2.7, -2.05);
        let wave_d = vec2<f32>(4.5, 5.2);
        let slope = wave_amp * (
                    0.075 * ripple_slope(wave_a, dot(wp, wave_a) + wt * 1.6, footprint)
                  + 0.048 * ripple_slope(wave_b, dot(wp, wave_b) - wt * 1.3, footprint)
                  + 0.022 * ripple_slope(wave_c, dot(wp, wave_c) + wt * 2.25, footprint)
                  + 0.010 * ripple_slope(wave_d, dot(wp, wave_d) - wt * 2.8, footprint));
        let n = normalize(base_normal - vec3<f32>(slope.x, 0.0, slope.y) * abs(base_normal.y));
        let ndv = clamp(abs(dot(n, view_dir)), 0.0, 1.0);
        let reflect_strength = clamp(frame.cloud_water.z, 0.0, 1.0);
        let fresnel = (0.02 + 0.88 * pow(1.0 - ndv, 5.0)) * reflect_strength;

        let reflected = reflect(-view_dir, n);
        let sky_refl = mix(frame.sky_horizon_fog.rgb, frame.sky_zenith_rain.rgb,
                           pow(clamp(reflected.y, 0.0, 1.0), 0.55));

        // Reconstruct the scene's view depth from reversed Z, then measure along the view ray.
        let z = textureLoad(scene_depth, vec2<i32>(in.clip_pos.xy), 0);
        let scene_view_depth = frame.viewport_depth.w / (z + frame.viewport_depth.z);
        let perspective_travel = (scene_view_depth * in.clip_pos.w - 1.0) * length(to_eye);
        let orthographic_travel = (in.clip_pos.z - z) / frame.viewport_depth.z;
        let travel = clamp(select(perspective_travel, orthographic_travel, frame.orthographic_view.w > 0.5), 0.0, 64.0);
        let shallow = exp(-travel * 0.22);
        let shore_depth = travel * abs(view_dir.y);
        let shore = (1.0 - smoothstep(0.08, 0.52, shore_depth)) * max(base_normal.y, 0.0)
                    * smoothstep(0.05, 0.20, view_dir.y) * select(0.0, 1.0, z > 0.0);
        let texture_fade = 1.0 - smoothstep(0.18, 0.70, max(footprint.x, footprint.y));
        let interference = sin(dot(wp, wave_c) + t * 1.8) * sin(dot(wp, wave_d) - t * 1.3);
        let caustics = max(interference, 0.0) * shallow * texture_fade * frame.cloud_water.w;

        let shadow = sample_csm_shadow(in.world_pos, base_normal, sun_dir);
        let skylight = in.ao_sky_block_emissive.y;
        let local_light = in.ao_sky_block_emissive.z;
        let light = 0.30 + skylight * (0.25 + 0.45 * sun_vis * mix(0.55, 1.0, shadow))
                    + local_light * local_light * 0.35;
        let deep_blue = vec3<f32>(0.014, 0.080, 0.175);
        let shallow_blue = vec3<f32>(0.045, 0.225, 0.335);
        let biome_tint = mix(vec3<f32>(1.0), clamp(in.tint_rgb * 2.5, vec3<f32>(0.48), vec3<f32>(1.3)), 0.32);
        let body = mix(deep_blue, shallow_blue, shallow) * biome_tint * light;
        let foam = vec3<f32>(0.38, 0.58, 0.69) * shore * (0.09 + 0.07 * interference * texture_fade) * light;

        let half_v = normalize(sun_dir + view_dir);
        let glint = pow(max(dot(n, half_v), 0.0), 72.0) * 0.95 * sun_vis * shadow * reflect_strength;
        let alpha = mix(mix(0.91, 0.31, shallow), 0.97, fresnel);
        let caustic_light = vec3<f32>(0.10, 0.19, 0.24) * caustics * sun_vis * shadow;
        let col = mix(body + foam + caustic_light, sky_refl * (0.45 + 0.55 * skylight), fresnel)
                + frame.sun_color_intensity.rgb * glint;
        return vec4<f32>(apply_atmospheric_fog(col, in.world_pos), alpha);
    }} else {{
        // Stained / Clear Glass & Ice
        let tex_albedo = textureSampleGrad(atlas_albedo, atlas_sampler, uvg.uv, uvg.dx, uvg.dy);
        let n = normalize(in.normal);
        let ndv = max(abs(dot(n, view_dir)), 0.01);
        let fresnel = 0.06 + 0.74 * pow(1.0 - ndv, 3.8);
        let refl = mix(frame.sky_horizon_fog.rgb, frame.sky_zenith_rain.rgb, 0.5);
        let half_v = normalize(sun_dir + view_dir);
        let spec = pow(max(dot(n, half_v), 0.0), 96.0) * 0.28 * sun_vis;

        let base = tex_albedo.rgb * in.tint_rgb;
        var col = mix(base * (0.45 + 0.75 * sun_vis), refl, fresnel * 0.52) + frame.sun_color_intensity.rgb * spec;
        col = apply_atmospheric_fog(col, in.world_pos);
        // Keep the vanilla texture coverage, including fully transparent pane pixels.
        let alpha = mix(tex_albedo.a, 1.0, fresnel * 0.16 * tex_albedo.a);
        return vec4<f32>(max(col, vec3<f32>(0.0)), alpha);
    }}
}}
"#
    )
}

pub fn entity_wgsl(ray_tracing: bool) -> String {
    let scene_lighting = scene_lighting_wgsl(ray_tracing);
    format!(
        r#"{FRAME_UNIFORMS_WGSL}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var shadow_tex: texture_depth_2d_array;
@group(0) @binding(2) var shadow_samp: sampler_comparison;

@group(1) @binding(0) var player_skins: texture_2d_array<f32>;
@group(1) @binding(1) var skin_sampler: sampler;

{CSM_SAMPLER_WGSL}
{scene_lighting}
{VANILLA_WGSL}

struct EntityVsIn {{
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) skin_layer: u32,
}};

struct EntityVsOut {{
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) @interpolate(flat) skin_layer: u32,
}};

@vertex
fn vs_entity(in: EntityVsIn) -> EntityVsOut {{
    var out: EntityVsOut;
    out.clip_pos = frame.view_proj * vec4<f32>(in.pos, 1.0);
    out.world_pos = in.pos;
    out.normal = in.normal;
    out.uv = in.uv;
    out.color = in.color;
    out.skin_layer = in.skin_layer;
    return out;
}}

@fragment
fn fs_entity(in: EntityVsOut) -> @location(0) vec4<f32> {{
    let is_skinned = in.skin_layer != 0xFFFFFFFFu;
    let safe_layer = select(0u, in.skin_layer, is_skinned);
    let skin_sample = textureSampleLevel(player_skins, skin_sampler, in.uv, i32(safe_layer), 0.0);

    if (is_skinned && skin_sample.a < 0.12) {{
        discard;
    }}

    if (!is_skinned && max(in.color.r, max(in.color.g, in.color.b)) > 1.01) {{
        // Linear HDR emissive particle (embers / fireflies)
        let dist = length(in.world_pos - frame.camera_pos_time.xyz);
        let fog_f = clamp(1.0 - exp(-dist / max(frame.post_params.w, 64.0) * (0.45 + frame.sky_horizon_fog.w * 0.5)), 0.0, 0.65);
        return vec4<f32>(in.color.rgb * (1.0 - fog_f), in.color.a);
    }}

    let albedo = select(pow(in.color.rgb, vec3<f32>(2.2)), skin_sample.rgb, is_skinned);
    let alpha = select(in.color.a, skin_sample.a, is_skinned);

    let n = normalize(in.normal);
    if (frame.lens_style.z > 0.5) {{
        return vec4<f32>(vanilla_fog(albedo * vanilla_light(n, 1.0, 0.0), in.world_pos), alpha);
    }}
    let sun_dir = normalize(frame.sun_dir_tod.xyz);
    let sun_vis = smoothstep(-0.08, 0.12, sun_dir.y);
    let shadow = scene_shadow(in.world_pos, n, sun_dir, in.clip_pos);

    let ndl = max(dot(n, sun_dir), 0.0);
    let direct = frame.sun_color_intensity.rgb * frame.sun_color_intensity.w * ndl * shadow * sun_vis;
    let cool_sky = mix(frame.sky_zenith_rain.rgb, frame.sky_horizon_fog.rgb, 0.42) * vec3<f32>(0.88, 0.96, 1.12);
    let hemi = mix(frame.sky_horizon_fog.rgb * 0.28, cool_sky * 0.78, n.y * 0.5 + 0.5) + vec3<f32>(0.035, 0.045, 0.072);
    var col = albedo * (direct + hemi);

    let dist = length(in.world_pos - frame.camera_pos_time.xyz);
    let fog_f = clamp(1.0 - exp(-dist / max(frame.post_params.w, 64.0) * (0.9 + frame.sky_horizon_fog.w)), 0.0, 0.90);
    col = mix(col, frame.sky_horizon_fog.rgb, fog_f);
    return vec4<f32>(max(col, vec3<f32>(0.0)), alpha);
}}
"#
    )
}

pub fn gizmo_wgsl() -> String {
    format!(
        r#"{FRAME_UNIFORMS_WGSL}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;

struct GizmoVsIn {{
    @location(0) pos: vec3<f32>,
    @location(1) color: vec4<f32>,
}};

struct GizmoVsOut {{
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
}};

@vertex
fn vs_gizmo(in: GizmoVsIn) -> GizmoVsOut {{
    var out: GizmoVsOut;
    out.clip_pos = frame.view_proj * vec4<f32>(in.pos, 1.0);
    out.color = in.color;
    return out;
}}

@fragment
fn fs_gizmo(in: GizmoVsOut) -> @location(0) vec4<f32> {{
    return in.color;
}}
"#
    )
}

pub fn post_wgsl() -> String {
    format!(
        r#"{FRAME_UNIFORMS_WGSL}

struct PostBlurUniforms {{
    params: vec4<f32>,
}};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> blur: PostBlurUniforms;
@group(0) @binding(2) var tex_primary: texture_2d<f32>;
@group(0) @binding(3) var tex_secondary: texture_2d<f32>;
@group(0) @binding(4) var linear_sampler: sampler;

struct FullscreenOut {{
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> FullscreenOut {{
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let p = pos[vid];
    var out: FullscreenOut;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}}

fn bright_tap(uv: vec2<f32>) -> vec4<f32> {{
    let col = textureSampleLevel(tex_primary, linear_sampler, uv, 0.0).rgb;
    let luma = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
    let threshold = blur.params.z;
    let knee = max(blur.params.w, 0.001);
    let soft = clamp(luma - threshold + knee, 0.0, 2.0 * knee);
    let contrib = max(luma - threshold, (soft * soft) / (4.0 * knee)) / max(luma, 0.0001);
    // Weighting by brightness keeps single hot pixels from flickering.
    let weight = 1.0 / (1.0 + luma);
    return vec4<f32>(col * max(contrib, 0.0) * weight, weight);
}}

@fragment
fn fs_bloom_bright(in: FullscreenOut) -> @location(0) vec4<f32> {{
    let texel = 1.0 / vec2<f32>(textureDimensions(tex_primary));
    let sum = bright_tap(in.uv + texel * vec2<f32>(-1.0, -1.0))
            + bright_tap(in.uv + texel * vec2<f32>( 1.0, -1.0))
            + bright_tap(in.uv + texel * vec2<f32>(-1.0,  1.0))
            + bright_tap(in.uv + texel * vec2<f32>( 1.0,  1.0));
    return vec4<f32>(sum.rgb / sum.a, 1.0);
}}

fn bloom_tap(uv: vec2<f32>, offset: vec2<f32>) -> vec3<f32> {{
    return textureSampleLevel(tex_primary, linear_sampler, uv + offset, 0.0).rgb;
}}

/// Halves the image with a wide 13-tap filter, so moving highlights do not shimmer.
@fragment
fn fs_bloom_down(in: FullscreenOut) -> @location(0) vec4<f32> {{
    let t = 1.0 / vec2<f32>(textureDimensions(tex_primary));
    let center = bloom_tap(in.uv, vec2<f32>(0.0)) * 0.125;
    let inner = (bloom_tap(in.uv, t * vec2<f32>(-1.0, -1.0)) + bloom_tap(in.uv, t * vec2<f32>(1.0, -1.0))
               + bloom_tap(in.uv, t * vec2<f32>(-1.0, 1.0)) + bloom_tap(in.uv, t * vec2<f32>(1.0, 1.0))) * 0.125;
    let edges = (bloom_tap(in.uv, t * vec2<f32>(0.0, -2.0)) + bloom_tap(in.uv, t * vec2<f32>(-2.0, 0.0))
               + bloom_tap(in.uv, t * vec2<f32>(2.0, 0.0)) + bloom_tap(in.uv, t * vec2<f32>(0.0, 2.0))) * 0.0625;
    let corners = (bloom_tap(in.uv, t * vec2<f32>(-2.0, -2.0)) + bloom_tap(in.uv, t * vec2<f32>(2.0, -2.0))
                 + bloom_tap(in.uv, t * vec2<f32>(-2.0, 2.0)) + bloom_tap(in.uv, t * vec2<f32>(2.0, 2.0))) * 0.03125;
    return vec4<f32>(center + inner + edges + corners, 1.0);
}}

/// Doubles the image with a tent filter. Blending adds it to the next finer level.
@fragment
fn fs_bloom_up(in: FullscreenOut) -> @location(0) vec4<f32> {{
    let t = 1.0 / vec2<f32>(textureDimensions(tex_primary));
    var sum = vec3<f32>(0.0);
    for (var y = -1; y <= 1; y += 1) {{
        for (var x = -1; x <= 1; x += 1) {{
            sum += bloom_tap(in.uv, t * vec2<f32>(f32(x), f32(y))) * f32((2 - abs(x)) * (2 - abs(y)));
        }}
    }}
    return vec4<f32>(sum / 16.0, 1.0);
}}

/// Adds one sample of a multi-sample frame. Very bright samples count less, which keeps edges
/// against the sun and lamps smooth after tone mapping.
@fragment
fn fs_accumulate(in: FullscreenOut) -> @location(0) vec4<f32> {{
    let col = max(textureLoad(tex_primary, vec2<i32>(in.clip_pos.xy), 0).rgb, vec3<f32>(0.0));
    let peak = max(col.r, max(col.g, col.b)) * exp2(frame.grade_params.x);
    let weight = 1.0 / (1.0 + peak * 0.25);
    return vec4<f32>(col * weight, weight);
}}

@fragment
fn fs_resolve(in: FullscreenOut) -> @location(0) vec4<f32> {{
    let sum = textureLoad(tex_primary, vec2<i32>(in.clip_pos.xy), 0);
    return vec4<f32>(sum.rgb / max(sum.a, 0.0001), 1.0);
}}

fn apply_color_grade(hdr: vec3<f32>) -> vec3<f32> {{
    let exposure = pow(2.0, frame.grade_params.x);
    var col = max(hdr * exposure, vec3<f32>(0.0));

    let luma = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
    let max_c = max(col.r, max(col.g, col.b));
    let min_c = min(col.r, min(col.g, col.b));
    let sat_est = (max_c - min_c) / max(max_c, 0.001);
    let vib_gain = 1.0 + (frame.grade_params.y - 1.0) * (1.0 - sat_est * 0.65);
    col = mix(vec3<f32>(luma), col, clamp(vib_gain * frame.grade_params.z, 0.0, 2.5));
    return max(col, vec3<f32>(0.0));
}}

{TONEMAP_WGSL}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {{
    let lo = c / 12.92;
    let hi = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}}

// The blurred bright-pass supplies light to streaks and optical ghosts.
fn lens_highlights(uv: vec2<f32>) -> vec3<f32> {{
    let inside = all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0));
    return textureSampleLevel(tex_secondary, linear_sampler, uv, 0.0).rgb * select(0.0, 1.0, inside);
}}

fn composite_scene(uv: vec2<f32>) -> vec3<f32> {{
    var scene = textureSampleLevel(tex_primary, linear_sampler, uv, 0.0).rgb;
    if (frame.lens_style.z > 0.5) {{ return scene; }}
    let radial = uv - 0.5;
    let radius = length(radial);
    if (frame.lens_effects.w > 0.0) {{
        let offset = radial * radius * frame.lens_effects.w * 0.018;
        scene.r = textureSampleLevel(tex_primary, linear_sampler, uv + offset, 0.0).r;
        scene.b = textureSampleLevel(tex_primary, linear_sampler, uv - offset, 0.0).b;
    }}
    if (frame.post_params.x > 0.0) {{
        scene += lens_highlights(uv) * frame.post_params.x * 0.85;
    }}
    if (frame.lens_effects.x > 0.0) {{
        var streak = vec3<f32>(0.0);
        for (var i = 1; i <= 12; i += 1) {{
            let t = f32(i) / 12.0;
            let offset = frame.lens_style.xy * mix(0.0015, 0.17, t * t);
            streak += (lens_highlights(uv - offset) + lens_highlights(uv + offset)) * (1.0 - t * 0.65);
        }}
        scene += streak * vec3<f32>(0.7, 0.85, 1.0) * frame.lens_effects.x * 0.115;
    }}
    if (frame.lens_effects.y > 0.0) {{
        let ghost_a = lens_highlights(0.5 - radial * 1.35) * vec3<f32>(0.52, 0.76, 1.0);
        let ghost_b = lens_highlights(0.5 + radial * 2.4) * vec3<f32>(1.0, 0.55, 0.33);
        let ghost_c = lens_highlights(0.5 - radial * 3.2) * vec3<f32>(0.47, 1.0, 0.72);
        scene += (ghost_a + ghost_b * 0.45 + ghost_c * 0.55) * frame.lens_effects.y * 0.56
                 * (1.0 - smoothstep(0.2, 0.72, radius));
    }}
    scene *= 1.0 - smoothstep(0.19, 0.71, radius) * frame.lens_effects.z * 0.8;
    return scene;
}}

/// Preserves raw graded linear HDR (`Rgba16Float`) + bloom for HDR10 PQ / HLG video export.
@fragment
fn fs_composite_hdr(in: FullscreenOut) -> @location(0) vec4<f32> {{
    let scene = composite_scene(in.uv);
    let graded = select(apply_color_grade(scene), scene, frame.lens_style.z > 0.5);
    return vec4<f32>(max(graded, vec3<f32>(0.0)), 1.0);
}}

/// Tonemaps HDR + bloom into sRGB intermediate buffer with perceptual luma packed in `.a` for FXAA 3.11.
@fragment
fn fs_tonemap_sdr(in: FullscreenOut) -> @location(0) vec4<f32> {{
    let scene = composite_scene(in.uv);
    let graded = select(apply_color_grade(scene), scene, frame.lens_style.z > 0.5);

    if (frame.lens_style.z > 0.5) {{
        let srgb = clamp(linear_to_srgb(scene), vec3<f32>(0.0), vec3<f32>(1.0));
        return vec4<f32>(srgb, dot(srgb, vec3<f32>(0.299, 0.587, 0.114)));
    }}

    let srgb = tonemap_to_srgb(graded, u32(round(frame.post_params.y)), frame.grade_params.w);
    let luma = dot(srgb, vec3<f32>(0.299, 0.587, 0.114));
    return vec4<f32>(srgb, luma);
}}

/// FXAA 3.11 Quality Pass operating on sRGB + packed luma (`tex_primary`).
@fragment
fn fs_fxaa(in: FullscreenOut) -> @location(0) vec4<f32> {{
    let rcp = frame.viewport_depth.xy;
    let uv = in.uv;

    let rgbl_m = textureSampleLevel(tex_primary, linear_sampler, uv, 0.0);
    let luma_m = rgbl_m.a;
    let luma_n = textureSampleLevel(tex_primary, linear_sampler, uv + vec2<f32>(0.0, -rcp.y), 0.0).a;
    let luma_s = textureSampleLevel(tex_primary, linear_sampler, uv + vec2<f32>(0.0,  rcp.y), 0.0).a;
    let luma_w = textureSampleLevel(tex_primary, linear_sampler, uv + vec2<f32>(-rcp.x, 0.0), 0.0).a;
    let luma_e = textureSampleLevel(tex_primary, linear_sampler, uv + vec2<f32>( rcp.x, 0.0), 0.0).a;

    let range_min = min(luma_m, min(min(luma_n, luma_s), min(luma_w, luma_e)));
    let range_max = max(luma_m, max(max(luma_n, luma_s), max(luma_w, luma_e)));
    let range = range_max - range_min;

    var final_srgb = rgbl_m.rgb;
    if (range >= max(0.0312, range_max * 0.125)) {{
        let luma_nw = textureSampleLevel(tex_primary, linear_sampler, uv + vec2<f32>(-rcp.x, -rcp.y), 0.0).a;
        let luma_ne = textureSampleLevel(tex_primary, linear_sampler, uv + vec2<f32>( rcp.x, -rcp.y), 0.0).a;
        let luma_sw = textureSampleLevel(tex_primary, linear_sampler, uv + vec2<f32>(-rcp.x,  rcp.y), 0.0).a;
        let luma_se = textureSampleLevel(tex_primary, linear_sampler, uv + vec2<f32>( rcp.x,  rcp.y), 0.0).a;

        let luma_ns = luma_n + luma_s;
        let luma_we = luma_w + luma_e;
        let subpix_luma = (2.0 * (luma_ns + luma_we) + (luma_nw + luma_ne + luma_sw + luma_se)) / 12.0;
        let subpix_t = clamp(abs(subpix_luma - luma_m) / max(range, 1e-5), 0.0, 1.0);
        let subpix_blend = ((-2.0 * subpix_t + 3.0) * subpix_t * subpix_t);
        let subpix_final = subpix_blend * subpix_blend * 0.75;

        let edge_h = abs(-2.0 * luma_w + luma_nw + luma_sw)
                   + abs(-2.0 * luma_m + luma_n + luma_s) * 2.0
                   + abs(-2.0 * luma_e + luma_ne + luma_se);
        let edge_v = abs(-2.0 * luma_n + luma_nw + luma_ne)
                   + abs(-2.0 * luma_m + luma_w + luma_e) * 2.0
                   + abs(-2.0 * luma_s + luma_sw + luma_se);
        let is_horiz = edge_h >= edge_v;

        let luma_p = select(luma_e, luma_s, is_horiz);
        let luma_n2 = select(luma_w, luma_n, is_horiz);
        let grad_p = abs(luma_p - luma_m);
        let grad_n = abs(luma_n2 - luma_m);
        let step_len = select(rcp.x, rcp.y, is_horiz);
        let dir_sign = select(-1.0, 1.0, grad_p >= grad_n);
        let luma_local_avg = 0.5 * (select(luma_n2, luma_p, grad_p >= grad_n) + luma_m);
        let grad_scaled = max(grad_p, grad_n) * 0.25;

        var uv_edge = uv;
        if (is_horiz) {{
            uv_edge.y += dir_sign * step_len * 0.5;
        }} else {{
            uv_edge.x += dir_sign * step_len * 0.5;
        }}
        let tangent = select(vec2<f32>(0.0, rcp.y), vec2<f32>(rcp.x, 0.0), is_horiz);

        var uv_p = uv_edge + tangent;
        var uv_n = uv_edge - tangent;
        var end_p = textureSampleLevel(tex_primary, linear_sampler, uv_p, 0.0).a - luma_local_avg;
        var end_n = textureSampleLevel(tex_primary, linear_sampler, uv_n, 0.0).a - luma_local_avg;
        var done_p = abs(end_p) >= grad_scaled;
        var done_n = abs(end_n) >= grad_scaled;

        for (var i = 0; i < 5; i = i + 1) {{
            if (done_p && done_n) {{ break; }}
            var m = 2.0;
            switch i {{
                case 0: {{ m = 1.5; }}
                case 3: {{ m = 4.0; }}
                case 4: {{ m = 8.0; }}
                default: {{}}
            }}
            if (!done_p) {{
                uv_p += tangent * m;
                end_p = textureSampleLevel(tex_primary, linear_sampler, uv_p, 0.0).a - luma_local_avg;
                done_p = abs(end_p) >= grad_scaled;
            }}
            if (!done_n) {{
                uv_n -= tangent * m;
                end_n = textureSampleLevel(tex_primary, linear_sampler, uv_n, 0.0).a - luma_local_avg;
                done_n = abs(end_n) >= grad_scaled;
            }}
        }}

        let dist_p = select(uv_p.y - uv.y, uv_p.x - uv.x, is_horiz);
        let dist_n = select(uv.y - uv_n.y, uv.x - uv_n.x, is_horiz);
        let is_closer_p = dist_p < dist_n;
        let dist_min = min(dist_p, dist_n);
        let span_len = max(dist_p + dist_n, 1e-5);
        let good_span = select((end_n < 0.0) != (luma_m - luma_local_avg < 0.0), (end_p < 0.0) != (luma_m - luma_local_avg < 0.0), is_closer_p);
        let edge_blend = select(0.0, 0.5 - dist_min / span_len, good_span);
        let pixel_offset = max(edge_blend, subpix_final);

        var uv_final = uv;
        if (is_horiz) {{
            uv_final.y += dir_sign * step_len * pixel_offset;
        }} else {{
            uv_final.x += dir_sign * step_len * pixel_offset;
        }}
        final_srgb = textureSampleLevel(tex_primary, linear_sampler, uv_final, 0.0).rgb;
    }}

    // Convert sRGB -> linear only when rendering into a hardware sRGB surface (so no double gamma!)
    let out_rgb = select(final_srgb, srgb_to_linear(final_srgb), frame.post_params.z > 0.5);
    return vec4<f32>(out_rgb, 1.0);
}}
"#
    )
}
