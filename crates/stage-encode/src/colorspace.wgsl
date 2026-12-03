// GPU Compute Shaders converting linear `Rgba16Float` HDR frames into encoder-ready
// packed byte buffers:
// - `cs_hdr_to_rgba8`      : SDR Rec.709 tonemapped + sRGB OETF -> packed RGBA8 (`rgba`)
// - `cs_hdr_to_yuv420p10`  : HDR10 PQ / HLG Rec.2020 -> planar 10-bit 4:2:0 (`yuv420p10le`)
// - `cs_hdr_to_p010`       : HDR10 PQ / HLG Rec.2020 -> semi-planar 10-bit 4:2:0 (`p010le`)
// - `cs_hdr_to_rgba64`     : 16-bit RGBA (`rgba64le`) for ProRes 4444

struct ColorspaceUniforms {
    width: u32,
    height: u32,
    /// 0 = SDR Rec.709, 1 = HDR10 PQ (ST.2084), 2 = HLG (Rec.2100)
    hdr_mode: u32,
    /// 0 = AgX Punchy, 1 = ACES Filmic, 2 = Khronos Neutral, 3 = Reinhard Ext
    tonemapper_id: u32,
    /// Peak luminance in nits for HDR PQ reference (e.g., 1000.0)
    peak_nits: f32,
    /// Reference diffuse white in nits (default 203.0 nits per ITU-R BT.2408)
    sdr_white_nits: f32,
    /// Display contrast pivot for SDR mode
    contrast: f32,
    vanilla: u32,
};

@group(0) @binding(0) var<uniform> cfg: ColorspaceUniforms;
@group(0) @binding(1) var hdr_input: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> out_words: array<u32>;

// Exact ITU-R BT.709 linear RGB -> BT.2020 linear RGB matrix
fn rec709_to_rec2020(c: vec3<f32>) -> vec3<f32> {
    let r = 0.6274039 * c.r + 0.3292830 * c.g + 0.0433131 * c.b;
    let g = 0.0690973 * c.r + 0.9195404 * c.g + 0.0113623 * c.b;
    let b = 0.0163914 * c.r + 0.0880133 * c.g + 0.8955953 * c.b;
    return max(vec3<f32>(r, g, b), vec3<f32>(0.0));
}

// SMPTE ST.2084 PQ OETF (input linear luminance normalized so 1.0 = 10,000 nits)
fn pq_oetf_channel(l_norm: f32) -> f32 {
    let m1 = 0.1593017578125;
    let m2 = 78.84375;
    let c1 = 0.8359375;
    let c2 = 18.8515625;
    let c3 = 18.6875;
    let y = clamp(l_norm, 0.0, 1.0);
    let ym1 = pow(y, m1);
    return pow((c1 + c2 * ym1) / (1.0 + c3 * ym1), m2);
}

fn encode_pq(linear_2020: vec3<f32>) -> vec3<f32> {
    let peak_scale = max(cfg.sdr_white_nits, 80.0) / 10000.0;
    let max_norm = clamp(cfg.peak_nits / 10000.0, 0.01, 1.0);
    let scaled = min(linear_2020 * peak_scale, vec3<f32>(max_norm));
    return vec3<f32>(
        pq_oetf_channel(scaled.r),
        pq_oetf_channel(scaled.g),
        pq_oetf_channel(scaled.b),
    );
}

// ARIB STD-B67 / ITU-R BT.2100 HLG OETF
fn hlg_oetf_channel(e_in: f32) -> f32 {
    let a = 0.17883277;
    let b = 0.28466892;
    let c = 0.55991073;
    let e = clamp(e_in, 0.0, 1.0);
    if (e <= 1.0 / 12.0) {
        return sqrt(3.0 * e);
    }
    return a * log(12.0 * e - b) + c;
}

fn encode_hlg(linear_2020: vec3<f32>) -> vec3<f32> {
    // Map scene linear 1.0 -> ~0.25 HLG reference, allowing 4x specular headroom up to 1.0
    let norm = clamp(linear_2020 * 0.25, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec3<f32>(
        hlg_oetf_channel(norm.r),
        hlg_oetf_channel(norm.g),
        hlg_oetf_channel(norm.b),
    );
}

fn tonemap_agx_punchy(val: vec3<f32>) -> vec3<f32> {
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
    var out = clamp(m_out * curved, vec3<f32>(0.0), vec3<f32>(1.0));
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

fn map_sdr_srgb(hdr: vec3<f32>) -> vec3<f32> {
    var mapped: vec3<f32>;
    if (cfg.vanilla != 0u) {
        return linear_to_srgb(clamp(hdr, vec3<f32>(0.0), vec3<f32>(1.0)));
    }
    switch cfg.tonemapper_id {
        case 0u: { mapped = tonemap_agx_punchy(hdr); }
        case 1u: { mapped = tonemap_aces(hdr); }
        case 2u: { mapped = tonemap_khronos_neutral(hdr); }
        default: { mapped = tonemap_reinhard_ext(hdr); }
    }
    let c = clamp(cfg.contrast, 0.5, 1.8);
    mapped = clamp((mapped - vec3<f32>(0.5)) * c + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0));
    return clamp(linear_to_srgb(mapped), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn encode_hdr_transfer(hdr_709: vec3<f32>) -> vec3<f32> {
    if (cfg.hdr_mode == 1u) {
        return encode_pq(rec709_to_rec2020(hdr_709));
    } else if (cfg.hdr_mode == 2u) {
        return encode_hlg(rec709_to_rec2020(hdr_709));
    } else {
        return map_sdr_srgb(hdr_709);
    }
}

// BT.2020 NCL RGB' -> Y'CbCr normalized (Y in [0,1], Cb/Cr in [-0.5, 0.5])
fn rgb_to_ycbcr_2020(rgb: vec3<f32>) -> vec3<f32> {
    let kr = 0.2627;
    let kb = 0.0593;
    let kg = 1.0 - kr - kb; // 0.6780
    let y = kr * rgb.r + kg * rgb.g + kb * rgb.b;
    let cb = (rgb.b - y) / (2.0 * (1.0 - kb));
    let cr = (rgb.r - y) / (2.0 * (1.0 - kr));
    return vec3<f32>(y, cb, cr);
}

fn quantize_y10(y: f32) -> u32 {
    return u32(clamp(round(64.0 + y * 876.0), 64.0, 940.0));
}

fn quantize_c10(c: f32) -> u32 {
    return u32(clamp(round(512.0 + c * 896.0), 64.0, 960.0));
}

// ------------------------------------------------------------------
// Entry 1: Linear Rgba16Float -> Packed RGBA8 (`rgba`)
// One invocation per pixel.
// ------------------------------------------------------------------
@compute @workgroup_size(8, 8, 1)
fn cs_hdr_to_rgba8(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= cfg.width || gid.y >= cfg.height) {
        return;
    }
    let hdr = textureLoad(hdr_input, vec2<i32>(i32(gid.x), i32(gid.y)), 0).rgb;
    let srgb = map_sdr_srgb(hdr);
    let r = u32(round(srgb.r * 255.0));
    let g = u32(round(srgb.g * 255.0));
    let b = u32(round(srgb.b * 255.0));
    let packed = r | (g << 8u) | (b << 16u) | (255u << 24u);
    out_words[gid.y * cfg.width + gid.x] = packed;
}

// ------------------------------------------------------------------
// Entry 2: Linear Rgba16Float -> Planar YUV420P10LE (`yuv420p10le`)
// One invocation per 4x2 luma block (2x1 chroma pairs) so every write
// aligns cleanly to 32-bit `u32` words (two 16-bit samples per word)!
// Width must be a multiple of 4, height a multiple of 2.
// ------------------------------------------------------------------
@compute @workgroup_size(8, 8, 1)
fn cs_hdr_to_yuv420p10(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bx = gid.x * 4u;
    let by = gid.y * 2u;
    if (bx >= cfg.width || by >= cfg.height) {
        return;
    }

    var y_vals: array<array<u32, 4>, 2>;
    var cb_sum = array<f32, 2>(0.0, 0.0);
    var cr_sum = array<f32, 2>(0.0, 0.0);

    for (var dy = 0u; dy < 2u; dy = dy + 1u) {
        for (var dx = 0u; dx < 4u; dx = dx + 1u) {
            let px = min(bx + dx, cfg.width - 1u);
            let py = min(by + dy, cfg.height - 1u);
            let hdr = textureLoad(hdr_input, vec2<i32>(i32(px), i32(py)), 0).rgb;
            let enc = encode_hdr_transfer(hdr);
            let ycc = rgb_to_ycbcr_2020(enc);
            y_vals[dy][dx] = quantize_y10(ycc.x);
            let c_idx = dx / 2u;
            cb_sum[c_idx] += ycc.y;
            cr_sum[c_idx] += ycc.z;
        }
    }

    // Write Y plane (width/2 u32 words per row)
    let y_row_words = cfg.width / 2u;
    for (var dy = 0u; dy < 2u; dy = dy + 1u) {
        let row_base = (by + dy) * y_row_words + (bx / 2u);
        out_words[row_base]      = y_vals[dy][0] | (y_vals[dy][1] << 16u);
        out_words[row_base + 1u] = y_vals[dy][2] | (y_vals[dy][3] << 16u);
    }

    // Write U and V planes (each has (width/2) * (height/2) u16 samples = (width*height)/8 u32 words)
    let y_plane_words = (cfg.width * cfg.height) / 2u;
    let c_plane_words = (cfg.width * cfg.height) / 8u;
    let c_row_words = cfg.width / 4u;
    let c_word_idx = gid.y * c_row_words + gid.x;

    let u0 = quantize_c10(cb_sum[0] * 0.25);
    let u1 = quantize_c10(cb_sum[1] * 0.25);
    let v0 = quantize_c10(cr_sum[0] * 0.25);
    let v1 = quantize_c10(cr_sum[1] * 0.25);

    out_words[y_plane_words + c_word_idx] = u0 | (u1 << 16u);
    out_words[y_plane_words + c_plane_words + c_word_idx] = v0 | (v1 << 16u);
}

// ------------------------------------------------------------------
// Entry 3: Linear Rgba16Float -> Semi-planar P010LE (`p010le`)
// 10-bit values shifted left by 6 bits into bits 6..15 of each u16.
// One invocation per 2x2 pixel block. Width & height must be even.
// ------------------------------------------------------------------
@compute @workgroup_size(8, 8, 1)
fn cs_hdr_to_p010(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bx = gid.x * 2u;
    let by = gid.y * 2u;
    if (bx >= cfg.width || by >= cfg.height) {
        return;
    }

    var y_vals: array<array<u32, 2>, 2>;
    var cb_sum = 0.0;
    var cr_sum = 0.0;

    for (var dy = 0u; dy < 2u; dy = dy + 1u) {
        for (var dx = 0u; dx < 2u; dx = dx + 1u) {
            let px = min(bx + dx, cfg.width - 1u);
            let py = min(by + dy, cfg.height - 1u);
            let hdr = textureLoad(hdr_input, vec2<i32>(i32(px), i32(py)), 0).rgb;
            let enc = encode_hdr_transfer(hdr);
            let ycc = rgb_to_ycbcr_2020(enc);
            y_vals[dy][dx] = quantize_y10(ycc.x) << 6u;
            cb_sum += ycc.y;
            cr_sum += ycc.z;
        }
    }

    let y_row_words = cfg.width / 2u;
    out_words[by * y_row_words + gid.x]        = y_vals[0][0] | (y_vals[0][1] << 16u);
    out_words[(by + 1u) * y_row_words + gid.x] = y_vals[1][0] | (y_vals[1][1] << 16u);

    let y_plane_words = (cfg.width * cfg.height) / 2u;
    let uv_row_words = cfg.width / 2u;
    let u = quantize_c10(cb_sum * 0.25) << 6u;
    let v = quantize_c10(cr_sum * 0.25) << 6u;
    out_words[y_plane_words + gid.y * uv_row_words + gid.x] = u | (v << 16u);
}

// ------------------------------------------------------------------
// Entry 4: Linear Rgba16Float -> Packed RGBA64LE (`rgba64le`, 16-bit/ch)
// Ideal for ProRes 4444 / 16-bit mastering pipelines.
// ------------------------------------------------------------------
@compute @workgroup_size(8, 8, 1)
fn cs_hdr_to_rgba64(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= cfg.width || gid.y >= cfg.height) {
        return;
    }
    let hdr = textureLoad(hdr_input, vec2<i32>(i32(gid.x), i32(gid.y)), 0).rgb;
    let enc = encode_hdr_transfer(hdr);
    let r = u32(clamp(round(enc.r * 65535.0), 0.0, 65535.0));
    let g = u32(clamp(round(enc.g * 65535.0), 0.0, 65535.0));
    let b = u32(clamp(round(enc.b * 65535.0), 0.0, 65535.0));
    let a = 65535u;
    let base = (gid.y * cfg.width + gid.x) * 2u;
    out_words[base]      = r | (g << 16u);
    out_words[base + 1u] = b | (a << 16u);
}
