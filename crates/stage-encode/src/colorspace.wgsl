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
    /// Corner and size of the text. No text has no size.
    overlay: vec4<u32>,
};

@group(0) @binding(0) var<uniform> cfg: ColorspaceUniforms;
@group(0) @binding(1) var hdr_input: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> out_words: array<u32>;
/// sRGB with the color multiplied by alpha.
@group(0) @binding(3) var overlay_picture: texture_2d<f32>;
@group(0) @binding(4) var lut_table: texture_3d<f32>;
@group(0) @binding(5) var lut_sampler: sampler;

fn overlay_at(x: u32, y: u32) -> vec4<f32> {
    let place = vec2<i32>(i32(x), i32(y)) - vec2<i32>(cfg.overlay.xy);
    if (any(place < vec2<i32>(0)) || any(place >= vec2<i32>(cfg.overlay.zw))) {
        return vec4<f32>(0.0);
    }
    return textureLoad(overlay_picture, place, 0);
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let hi = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(hi, c / 12.92, c <= vec3<f32>(0.04045));
}

/// Puts text over an encoded colour. In HDR its white is as bright as paper.
fn with_overlay(encoded: vec3<f32>, x: u32, y: u32, hdr: bool) -> vec3<f32> {
    let text = overlay_at(x, y);
    if (text.a <= 0.0) { return encoded; }
    if (!hdr) { return encoded * (1.0 - text.a) + text.rgb; }
    let wide = rec709_to_rec2020(srgb_to_linear(text.rgb / text.a));
    let color = select(encode_hlg(wide), encode_pq(wide), cfg.hdr_mode == 1u);
    return mix(encoded, color, text.a);
}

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
    let scaled = soft_peak(linear_2020 * peak_scale, max_norm);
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
    // Map scene linear 1.0 -> ~0.25 HLG reference, leaving 4x headroom for highlights
    let norm = soft_peak(linear_2020 * 0.25, 1.0);
    return vec3<f32>(
        hlg_oetf_channel(norm.r),
        hlg_oetf_channel(norm.g),
        hlg_oetf_channel(norm.b),
    );
}

fn map_sdr_srgb(hdr: vec3<f32>) -> vec3<f32> {
    var srgb: vec3<f32>;
    if (cfg.vanilla != 0u) {
        srgb = linear_to_srgb(clamp(hdr, vec3<f32>(0.0), vec3<f32>(1.0)));
    } else {
        srgb = tonemap_to_srgb(hdr, cfg.tonemapper_id, cfg.contrast);
    }
    return apply_lut(srgb, lut_table, lut_sampler);
}

/// Rolls highlights off towards `peak` instead of clipping them. Scaling every channel by the
/// same factor keeps the hue of bright lights.
fn soft_peak(color: vec3<f32>, peak: f32) -> vec3<f32> {
    let brightest = max(color.r, max(color.g, color.b));
    let knee = peak * 0.6;
    if (brightest <= knee) { return color; }
    let range = peak - knee;
    let rolled = knee + range * (1.0 - exp(-(brightest - knee) / range));
    return color * (rolled / brightest);
}

/// The contrast control for HDR output, with the same pivot as the SDR grade.
fn hdr_contrast(color: vec3<f32>) -> vec3<f32> {
    if (cfg.vanilla != 0u) { return color; }
    let c = clamp(cfg.contrast, 0.25, 4.0);
    return 0.5 * pow(max(color, vec3<f32>(0.0)) * 2.0, vec3<f32>(c));
}

fn encode_hdr_transfer(hdr_709: vec3<f32>) -> vec3<f32> {
    if (cfg.hdr_mode == 1u) {
        return encode_pq(rec709_to_rec2020(hdr_contrast(hdr_709)));
    } else if (cfg.hdr_mode == 2u) {
        return encode_hlg(rec709_to_rec2020(hdr_contrast(hdr_709)));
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
    let srgb = with_overlay(map_sdr_srgb(hdr), gid.x, gid.y, false);
    // Ordered noise below one code value hides 8-bit banding in skies. It is fixed per pixel,
    // so it does not flicker or cost bitrate, and pure black and white stay exact.
    let noise = fract(52.9829189 * fract(dot(vec2<f32>(gid.xy), vec2<f32>(0.06711056, 0.00583715))));
    let code = vec3<u32>(min(floor(srgb * 255.0 + noise), vec3<f32>(255.0)));
    let r = code.r;
    let g = code.g;
    let b = code.b;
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
            let enc = with_overlay(encode_hdr_transfer(hdr), px, py, cfg.hdr_mode != 0u);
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
            let enc = with_overlay(encode_hdr_transfer(hdr), px, py, cfg.hdr_mode != 0u);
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
    let enc = with_overlay(encode_hdr_transfer(hdr), gid.x, gid.y, cfg.hdr_mode != 0u);
    let r = u32(clamp(round(enc.r * 65535.0), 0.0, 65535.0));
    let g = u32(clamp(round(enc.g * 65535.0), 0.0, 65535.0));
    let b = u32(clamp(round(enc.b * 65535.0), 0.0, 65535.0));
    let a = 65535u;
    let base = (gid.y * cfg.width + gid.x) * 2u;
    out_words[base]      = r | (g << 16u);
    out_words[base + 1u] = b | (a << 16u);
}

// BT.709 NCL RGB' -> Y'CbCr normalized (Y in [0,1], Cb/Cr in [-0.5, 0.5])
fn rgb_to_ycbcr_709(rgb: vec3<f32>) -> vec3<f32> {
    let kr = 0.2126;
    let kb = 0.0722;
    let kg = 1.0 - kr - kb; // 0.7152
    let y = kr * rgb.r + kg * rgb.g + kb * rgb.b;
    let cb = (rgb.b - y) / (2.0 * (1.0 - kb));
    let cr = (rgb.r - y) / (2.0 * (1.0 - kr));
    return vec3<f32>(y, cb, cr);
}

// ------------------------------------------------------------------
// Entry 5: Linear Rgba16Float -> Semi-planar NV12 (`nv12`, 8-bit 4:2:0)
// 1.5 bytes/px (62.5% smaller than RGBA8) and removes FFmpeg CPU swscale.
// One invocation per 4x2 pixel block so every write is an aligned u32 word.
// Width must be a multiple of 4, height a multiple of 2.
// ------------------------------------------------------------------
@compute @workgroup_size(8, 8, 1)
fn cs_hdr_to_nv12(@builtin(global_invocation_id) gid: vec3<u32>) {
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
            let srgb = with_overlay(map_sdr_srgb(hdr), px, py, false);
            let ycc = rgb_to_ycbcr_709(srgb);
            // Fixed per-pixel ordered dither < 1 LSB hides banding in skies.
            let noise = fract(52.9829189 * fract(dot(vec2<f32>(f32(px), f32(py)), vec2<f32>(0.06711056, 0.00583715))));
            y_vals[dy][dx] = u32(clamp(floor(16.0 + ycc.x * 219.0 + noise), 16.0, 235.0));
            let c_idx = dx / 2u;
            cb_sum[c_idx] += ycc.y;
            cr_sum[c_idx] += ycc.z;
        }
    }

    let y_row_words = cfg.width / 4u;
    for (var dy = 0u; dy < 2u; dy = dy + 1u) {
        out_words[(by + dy) * y_row_words + gid.x] =
            y_vals[dy][0] | (y_vals[dy][1] << 8u) | (y_vals[dy][2] << 16u) | (y_vals[dy][3] << 24u);
    }

    let y_plane_words = (cfg.width * cfg.height) / 4u;
    let u0 = u32(clamp(round(128.0 + (cb_sum[0] * 0.25) * 224.0), 16.0, 240.0));
    let v0 = u32(clamp(round(128.0 + (cr_sum[0] * 0.25) * 224.0), 16.0, 240.0));
    let u1 = u32(clamp(round(128.0 + (cb_sum[1] * 0.25) * 224.0), 16.0, 240.0));
    let v1 = u32(clamp(round(128.0 + (cr_sum[1] * 0.25) * 224.0), 16.0, 240.0));
    out_words[y_plane_words + gid.y * y_row_words + gid.x] =
        u0 | (v0 << 8u) | (u1 << 16u) | (v1 << 24u);
}
