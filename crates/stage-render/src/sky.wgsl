// Sky shared by the sky pass, reflections and cloud shadows. The rows of `frame.sky` are packed in
// `sky.rs`. The path tracer runs this file too: `stage-nvidia/src/wgsl_to_cuda.rs` translates it, so
// keep each function head on one line and give every condition parentheses.

fn sky_hash(p: vec3<i32>) -> vec3<f32> {
    var v = bitcast<vec3<u32>>(p) * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v = v >> vec3<u32>(8u);
    return vec3<f32>(f32(v.x), f32(v.y), f32(v.z)) / 16777216.0;
}

fn sky_noise2(p: vec2<f32>, seed: i32) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = sky_hash(vec3<i32>(i.x, i.y, seed)).x;
    let b = sky_hash(vec3<i32>(i.x + 1, i.y, seed)).x;
    let c = sky_hash(vec3<i32>(i.x, i.y + 1, seed)).x;
    let d = sky_hash(vec3<i32>(i.x + 1, i.y + 1, seed)).x;
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn sky_noise3(p: vec3<f32>) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = mix(sky_hash(i).x, sky_hash(i + vec3<i32>(1, 0, 0)).x, u.x);
    let b = mix(sky_hash(i + vec3<i32>(0, 1, 0)).x, sky_hash(i + vec3<i32>(1, 1, 0)).x, u.x);
    let c = mix(sky_hash(i + vec3<i32>(0, 0, 1)).x, sky_hash(i + vec3<i32>(1, 0, 1)).x, u.x);
    let d = mix(sky_hash(i + vec3<i32>(0, 1, 1)).x, sky_hash(i + vec3<i32>(1, 1, 1)).x, u.x);
    return mix(mix(a, b, u.y), mix(c, d, u.y), u.z);
}

fn sky_fbm2(p_in: vec2<f32>, octaves: i32) -> f32 {
    var p = p_in;
    var value = 0.0;
    var amp = 0.5;
    var total = 0.0;
    for (var i = 0; i < octaves; i = i + 1) {
        value += amp * sky_noise2(p, i);
        total += amp;
        p = vec2<f32>(p.x * 1.62 - p.y * 1.21, p.x * 1.21 + p.y * 1.62) + vec2<f32>(13.7, 7.3);
        amp *= 0.5;
    }
    return value / total;
}

fn sky_fbm3(p_in: vec3<f32>, octaves: i32) -> f32 {
    var p = p_in;
    var value = 0.0;
    var amp = 0.5;
    var total = 0.0;
    for (var i = 0; i < octaves; i = i + 1) {
        value += amp * sky_noise3(p);
        total += amp;
        p = p.yzx * 2.03 + vec3<f32>(7.1, 3.7, 11.3);
        amp *= 0.5;
    }
    return value / total;
}

fn sky_turn(d: vec3<f32>) -> vec3<f32> {
    // Inverse of the star rotation.
    let q = vec4<f32>(-frame.sky[5].xyz, frame.sky[5].w);
    return d + 2.0 * cross(q.xyz, cross(q.xyz, d) + q.w * d);
}

/// One layer of stars on the faces of a cube, at most one star per cell.
fn star_layer(d: vec3<f32>, cells: f32, chance: f32, gain: f32, pixel: f32, seed: i32) -> vec3<f32> {
    let a = abs(d);
    var face = 0;
    var uv = vec2<f32>(0.0);
    var major = 1.0;
    if (a.x >= a.y && a.x >= a.z) {
        face = select(1, 0, d.x > 0.0); major = a.x; uv = d.yz / a.x;
    } else if (a.y >= a.z) {
        face = select(3, 2, d.y > 0.0); major = a.y; uv = d.xz / a.y;
    } else {
        face = select(5, 4, d.z > 0.0); major = a.z; uv = d.xy / a.z;
    }
    let g = uv * cells;
    let cell = floor(g);
    let key = vec3<i32>(vec2<i32>(cell), seed + face);
    let r = sky_hash(key);
    if (r.z > chance) { return vec3<f32>(0.0); }
    let look = sky_hash(key + vec3<i32>(0, 0, 64));
    let center = (cell + 0.25 + 0.5 * r.xy) / cells;
    var star = vec3<f32>(0.0);
    if (face < 2) { star = vec3<f32>(sign(d.x), center.x, center.y); }
    else if (face < 4) { star = vec3<f32>(center.x, sign(d.y), center.y); }
    else { star = vec3<f32>(center.x, center.y, sign(d.z)); }
    star = normalize(star);
    let magnitude = 0.10 + 0.90 * pow(look.x, 7.0);
    let size = 0.00085 * frame.sky[6].z * (0.75 + 0.85 * magnitude);
    let twinkle = 1.0 - frame.sky[6].w * (0.5 + 0.5 * sin(frame.sky[19].w * (2.5 + 6.0 * look.z) + look.z * 97.0));
    let tint = mix(mix(vec3<f32>(1.0, 0.72, 0.48), vec3<f32>(1.0, 0.96, 0.90), smoothstep(0.0, 0.35, look.y)),
                   vec3<f32>(0.66, 0.79, 1.0), smoothstep(0.45, 1.0, look.y));
    if (frame.lens_style.z > 0.5) {
        // Square stars like in the game.
        let away = abs(uv - center);
        let edge = 0.0024 * frame.sky[6].z * (0.6 + 0.8 * look.x);
        return vec3<f32>(0.55 * twinkle * gain) * (1.0 - smoothstep(edge - pixel * 0.3, edge + pixel * 0.3, max(away.x, away.y)));
    }
    // Stars smaller than a pixel get dimmer instead of flickering.
    let radius = max(size, pixel * 0.75);
    let away = length(d - star) / radius;
    let energy = max((size * size) / (radius * radius), 0.16);
    return tint * (exp(-away * away * 1.6) * magnitude * twinkle * energy * gain);
}

const GALAXY_POLE: vec3<f32> = vec3<f32>(0.5145, 0.4287, -0.7427);
const GALAXY_CORE: vec3<f32> = vec3<f32>(0.6402, -0.7682, 0.0001);

/// Stars, planets and the Milky Way.
fn star_sky(ray: vec3<f32>, pixel: f32) -> vec3<f32> {
    let fade = smoothstep(-0.02, 0.16, ray.y);
    if (fade <= 0.0) { return vec3<f32>(0.0); }
    let d = sky_turn(ray);
    let latitude = dot(d, GALAXY_POLE);
    let band = exp(-latitude * latitude * 34.0);
    var color = vec3<f32>(0.0);
    let stars = frame.sky[6].x;
    if (stars > 0.0) {
        let density = frame.sky[6].y;
        let milky = min(frame.sky[7].x, 1.5) * band;
        color += star_layer(d, 26.0, density * 0.55, 3.4 * stars, pixel, 0);
        if (frame.lens_style.z < 0.5) {
            color += star_layer(d, 74.0, density * (0.45 + 0.4 * milky), 1.15 * stars, pixel, 8);
            color += star_layer(d, 170.0, density * (0.30 + 0.6 * milky), 0.40 * stars, pixel, 16);
        }
    }
    if (frame.sky[7].x > 0.0 && band > 0.01) {
        let core = pow(max(dot(d, GALAXY_CORE) * 0.5 + 0.5, 0.0), 5.0);
        let clouds = sky_fbm3(d * 5.0, 4);
        let dust = smoothstep(0.44, 0.66, sky_fbm3(d * 8.5 + 21.0, 4)) * exp(-latitude * latitude * 150.0);
        let glow = band * (0.35 + 1.25 * core) * smoothstep(0.22, 0.78, clouds) * (1.0 - 0.88 * dust);
        let tint = mix(vec3<f32>(0.52, 0.66, 1.0), vec3<f32>(1.0, 0.80, 0.60), clamp(core * 1.6, 0.0, 1.0));
        let nebula = vec3<f32>(0.95, 0.28, 0.42) * band * smoothstep(0.52, 0.86, sky_fbm3(d * 9.0 + 5.0, 4)) * 0.16;
        color += (tint * glow * 0.19 + nebula * 0.4) * frame.sky[7].x;
    }
    if (frame.sky[7].y > 0.0) {
        color += planet(d, vec3<f32>(0.8427, 0.3511, 0.4082), vec3<f32>(1.0, 0.95, 0.80), 1.35, pixel);
        color += planet(d, vec3<f32>(-0.3612, 0.6020, 0.7121), vec3<f32>(1.0, 0.86, 0.68), 1.10, pixel);
        color += planet(d, vec3<f32>(-0.7977, 0.1595, -0.5815), vec3<f32>(1.0, 0.46, 0.26), 0.90, pixel);
    }
    return color * fade;
}

fn planet(d: vec3<f32>, at: vec3<f32>, tint: vec3<f32>, size: f32, pixel: f32) -> vec3<f32> {
    let radius = max(0.0016 * size, pixel);
    let away = length(d - at) / radius;
    return tint * ((exp(-away * away) * 3.2 + exp(-away * 0.55) * 0.10) * frame.sky[7].y);
}

/// Light curtains between a sharp lower edge and a long fading top.
fn aurora_sky(ray: vec3<f32>, steps: i32, jitter: f32) -> vec3<f32> {
    let amount = frame.sky[8].x;
    if (amount <= 0.001 || ray.y < 0.015) { return vec3<f32>(0.0); }
    let phase = frame.sky[8].z;
    let toward = frame.sky[11].xy;
    let coverage = frame.sky[8].y;
    let low = frame.sky[9].rgb;
    let high = frame.sky[10].rgb;
    var sum = vec3<f32>(0.0);
    let flat_dir = vec2<f32>(dot(ray.xz, toward), dot(ray.xz, vec2<f32>(-toward.y, toward.x)));
    let slope = 1.0 / (ray.y + 0.09);
    let reach = frame.sky[9].w * 0.9;
    let spread = length(flat_dir) * slope * reach / f32(steps);
    let width = max(0.075, spread * 0.55);
    for (var i = 0; i < steps; i = i + 1) {
        let u = (f32(i) + jitter) / f32(steps);
        let p = flat_dir * slope * (1.0 + reach * u);
        let warp = 0.55 * sin(p.y * 0.8 + phase * 0.06)
                 + (sky_noise2(vec2<f32>(p.y * 0.75 + phase * 0.035, phase * 0.02), 31) - 0.5) * 2.1
                 + (sky_noise2(vec2<f32>(p.y * 2.6 - phase * 0.05, phase * 0.04), 32) - 0.5) * 0.45;
        let across = (p.x + warp) / 1.5;
        let index = floor(across);
        let off = (fract(across) - 0.5) * 1.5;
        let curtain = exp(-off * off / (width * width)) * (0.075 / width) + exp(-abs(off) * 5.0) * 0.07;
        let patches = sky_noise2(vec2<f32>(p.y * 0.42 + phase * 0.03, index * 3.7), 33);
        let shown = smoothstep(0.86 - coverage * 0.80, 1.08 - coverage * 0.62, patches);
        let fine = sky_noise2(vec2<f32>(p.y * 13.0 + phase * 0.45, index), 34);
        let rays = mix(1.0, 0.25 + 1.5 * fine * fine, frame.sky[8].w);
        let height = smoothstep(0.0, 0.07, u) * exp(-u * (3.6 - 1.2 * fine));
        let tint = mix(low, high, smoothstep(0.12, 0.70, u))
                 + vec3<f32>(0.85, 0.16, 0.42) * (1.0 - smoothstep(0.02, 0.13, u)) * 0.40;
        sum += tint * (curtain * shown * rays * height);
    }
    let far = smoothstep(0.015, 0.14, ray.y);
    return sum * (amount * far * 9.0 / f32(steps));
}

fn moon_sky(ray: vec3<f32>, below: vec3<f32>) -> vec3<f32> {
    let moon = frame.sky[2];
    let c = dot(ray, moon.xyz);
    if (c <= 0.0) { return below; }
    let light = frame.sky[3].rgb;
    let phase = frame.sky[4].xy;
    let full = 0.5 + 0.5 * phase.y;
    let halo = pow(c, 1100.0) * 0.30 + pow(c, 60.0) * 0.050;
    var color = below + light * halo * full * select(1.0, 0.0, frame.lens_style.z > 0.5);
    let reference = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(moon.y) > 0.95);
    let right = normalize(cross(moon.xyz, reference));
    let up = cross(right, moon.xyz);
    var p = vec2<f32>(dot(ray, right), dot(ray, up)) / moon.w;
    if (frame.lens_style.z > 0.5) {
        if (max(abs(p.x), abs(p.y)) > 1.0) { return color; }
        p = (floor(p * 4.0) + 0.5) / 4.0;
        let edge = p.x * phase.x + sqrt(max(1.0 - p.x * p.x, 0.0)) * phase.y;
        let spots = 0.78 + 0.22 * sky_hash(vec3<i32>(vec2<i32>(floor(p * 4.0)), 77)).x;
        return mix(color, light * 0.92 * spots, frame.sky[3].w * step(0.0, edge));
    }
    let r2 = dot(p, p);
    if (r2 > 1.1) { return color; }
    let n = vec3<f32>(p, sqrt(max(1.0 - r2, 0.0)));
    let lit = smoothstep(-0.04, 0.16, n.x * phase.x + n.z * phase.y);
    let seas = smoothstep(0.42, 0.62, sky_fbm3(n * 1.9 + 4.0, 3));
    let craters = sky_fbm3(n * 8.0 + 9.0, 3);
    let ground = (1.0 - 0.42 * seas) * (0.72 + 0.56 * craters);
    let disc = 1.0 - smoothstep(0.94, 1.02, sqrt(r2));
    // The dark side hides the stars behind it and glows faintly.
    let face = light * ground * (lit * 0.62 + 0.006) + frame.sky_zenith_rain.rgb * (1.0 - lit) * 0.9;
    return mix(color, face, disc * clamp(frame.sky[3].w * 2.0, 0.0, 1.0));
}

fn sun_sky(ray: vec3<f32>, below: vec3<f32>, disc_on: f32) -> vec3<f32> {
    let sun = frame.sky[0];
    let seen = frame.sky[1].w * (1.0 - frame.sky_zenith_rain.w * 0.94);
    if (seen <= 0.0) { return below; }
    let color = frame.sky[1].rgb;
    let c = dot(ray, sun.xyz);
    let eclipse = frame.sky[4].z;
    if (frame.lens_style.z > 0.5) {
        let reference = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(sun.y) > 0.95);
        let right = normalize(cross(sun.xyz, reference));
        let up = cross(right, sun.xyz);
        let square = max(abs(dot(ray, right)), abs(dot(ray, up)));
        let disc = (1.0 - smoothstep(sun.w * 1.05, sun.w * 1.17, square)) * step(0.0, c);
        return mix(below, vec3<f32>(1.0, 0.92, 0.70) * (1.0 - eclipse), disc * seen * disc_on);
    }
    let total = smoothstep(0.90, 1.0, eclipse);
    let open = 1.0 - 0.97 * smoothstep(0.55, 1.0, eclipse);
    let wet = 1.0 - frame.sky_zenith_rain.w * 0.82;
    var glow = pow(max(c, 0.0), 5.0) * 0.36 + pow(max(c, 0.0), 48.0) * 1.10;
    var result = below + color * (glow * frame.sky[1].w * wet * open);
    if (disc_on <= 0.0 || c < 0.9) { return result; }
    let reference = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(sun.y) > 0.95);
    let right = normalize(cross(sun.xyz, reference));
    let up = cross(right, sun.xyz);
    let p = vec2<f32>(dot(ray, right), dot(ray, up)) / sun.w;
    let r = length(p);
    let limb = 0.55 + 0.45 * sqrt(max(1.0 - min(r * r, 1.0), 0.0));
    let disc = (1.0 - smoothstep(0.90, 1.05, r)) * limb;
    // The moon slides in from the side.
    let cover = 1.0 - smoothstep(0.98, 1.06, length(p - vec2<f32>((1.0 - eclipse) * 2.15, 0.0)));
    let hidden = cover * step(0.001, eclipse);
    result += color * (disc * (1.0 - hidden) * 9.5 * seen);
    if (total > 0.0) {
        let angle = atan2(p.y, p.x);
        let streaks = 0.55 + 0.9 * sky_noise2(vec2<f32>(cos(angle), sin(angle)) * 3.2 + 9.0, 51)
                    + 0.35 * sky_noise2(vec2<f32>(cos(angle), sin(angle)) * 9.0, 52);
        let corona = exp(-max(r - 1.0, 0.0) * 1.7) * streaks * 0.9 + exp(-max(r - 1.0, 0.0) * 14.0) * 1.6;
        result = mix(result, vec3<f32>(0.004, 0.005, 0.009), cover * total);
        result += vec3<f32>(0.90, 0.94, 1.0) * (corona * total * (1.0 - cover) * seen);
    }
    return result;
}

fn rainbow_color(t: f32) -> vec3<f32> {
    // From violet at 0 to red at 1.
    let r = exp(-pow((t - 0.86) / 0.17, 2.0)) + 0.30 * exp(-pow((t - 0.04) / 0.09, 2.0));
    let g = exp(-pow((t - 0.56) / 0.17, 2.0));
    let b = exp(-pow((t - 0.24) / 0.16, 2.0));
    return vec3<f32>(r, g, b);
}

/// Rainbow, ice halo and side suns.
fn optics_sky(ray: vec3<f32>) -> vec3<f32> {
    var color = vec3<f32>(0.0);
    let sun = frame.sky[0].xyz;
    let bow = frame.sky[11].w * smoothstep(-0.02, 0.06, sun.y);
    if (bow > 0.0) {
        let away = degrees(acos(clamp(-dot(ray, sun), -1.0, 1.0)));
        let ground = smoothstep(-0.03, 0.05, ray.y);
        let first = (away - 39.6) / 2.9;
        let second = 1.0 - (away - 50.0) / 4.0;
        color += rainbow_color(first) * step(-0.5, first) * step(first, 1.6) * (0.30 * bow * ground);
        color += rainbow_color(second) * step(-0.6, second) * step(second, 1.5) * (0.085 * bow * ground);
        color += vec3<f32>(0.035) * (1.0 - smoothstep(37.0, 40.5, away)) * bow * ground;
    }
    let halo = frame.sky[4].w;
    if (halo > 0.0) {
        for (var i = 0; i < 2; i = i + 1) {
            let source = select(frame.sky[2].xyz, sun, i == 0);
            let light = select(frame.sky[3].rgb * 0.16, frame.sky[1].rgb * frame.sky[1].w, i == 0);
            let away = degrees(acos(clamp(dot(ray, source), -1.0, 1.0)));
            let edge = away - 21.8;
            let ring = smoothstep(-0.5, 0.2, edge) * exp(-max(edge, 0.0) * 0.55);
            let tint = mix(vec3<f32>(1.0, 0.62, 0.42), vec3<f32>(0.86, 0.93, 1.0), smoothstep(0.0, 1.4, edge));
            let level = ray.y - source.y;
            let side = exp(-level * level * 900.0) * exp(-pow((away - 22.8) / 1.5, 2.0));
            color += light * tint * ((ring * 0.20 + side * 1.1) * halo * smoothstep(-0.02, 0.05, ray.y));
        }
    }
    return color;
}

fn meteor_sky(ray: vec3<f32>) -> vec3<f32> {
    var color = vec3<f32>(0.0);
    for (var i = 0; i < 3; i = i + 1) {
        let head = frame.sky[12 + i * 2];
        if (head.w <= 0.0) { continue; }
        let tail = frame.sky[13 + i * 2].xyz;
        let way = tail - head.xyz;
        let t = clamp(dot(ray - head.xyz, way) / max(dot(way, way), 1e-6), 0.0, 1.0);
        let away = length(ray - (head.xyz + way * t));
        let width = mix(0.0024, 0.0007, t);
        let glow = exp(-pow(away / width, 2.0)) * pow(1.0 - t, 1.8) + exp(-away * 260.0) * (1.0 - t) * 0.07;
        color += mix(vec3<f32>(0.85, 1.0, 0.92), vec3<f32>(1.0, 0.72, 0.42), t) * (glow * head.w * 3.0);
    }
    return color;
}

/// The light of a strike and, close to its direction, the channel itself.
fn lightning_sky(ray: vec3<f32>, channel: f32) -> vec3<f32> {
    let flash = frame.sky[19].x;
    if (flash <= 0.002) { return vec3<f32>(0.0); }
    let azimuth = frame.sky[19].y;
    let toward = vec2<f32>(sin(azimuth), -cos(azimuth));
    let flat_dir = ray.xz / max(length(ray.xz), 1e-4);
    let ahead = dot(flat_dir, toward);
    let side = flat_dir.x * toward.y - flat_dir.y * toward.x;
    var glow = 0.05;
    if (ahead > 0.0) { glow += exp(-side * side * 5.0) * exp(-abs(ray.y) * 2.2) * smoothstep(-0.12, 0.10, ray.y) * 0.75; }
    var color = vec3<f32>(0.55, 0.62, 0.95) * glow;
    if (channel > 0.0 && ahead > 0.0 && ray.y > -0.02 && ray.y < 0.34) {
        let seed = i32(floor(frame.sky[19].z));
        let bend = (sky_noise2(vec2<f32>(ray.y * 16.0, 0.5), seed) - 0.5) * 0.16
                 + (sky_noise2(vec2<f32>(ray.y * 60.0, 1.5), seed) - 0.5) * 0.035;
        let branch = bend + (0.22 - ray.y) * 0.55 * (sky_hash(vec3<i32>(seed, 5, 5)).x - 0.5)
                   + (sky_noise2(vec2<f32>(ray.y * 48.0, 7.5), seed) - 0.5) * 0.05;
        let main = exp(-abs(side - bend) * 900.0) * 14.0 + exp(-abs(side - bend) * 90.0) * 0.6;
        let other = exp(-abs(side - branch) * 1300.0) * 5.0 * step(ray.y, 0.22) * step(0.07, ray.y);
        color += vec3<f32>(0.78, 0.84, 1.0) * ((main + other) * channel);
    }
    return color * flash;
}

/// Height map of the cloud layer, from 0 to 1.
fn cloud_shape(at: vec2<f32>, octaves: i32) -> f32 {
    return sky_fbm2((at + frame.sky[18].zw) * 0.0026, octaves);
}

fn cloud_threshold() -> f32 {
    return mix(0.72, 0.30, clamp(frame.cloud_water.x + frame.sky_zenith_rain.w * 0.30, 0.0, 1.0));
}

/// Lets the sky shine through and returns the clouds in front of it.
fn cloud_sky(ray: vec3<f32>, below: vec3<f32>, steps: i32, jitter: f32) -> vec3<f32> {
    let eye = frame.camera_pos_time.xyz;
    let sun = frame.sky[0].xyz;
    let day = smoothstep(-0.12, 0.12, sun.y) * (1.0 - 0.94 * smoothstep(0.55, 1.0, frame.sky[4].z));
    let rain = frame.sky_zenith_rain.w;
    let zenith = frame.sky_zenith_rain.rgb;
    let horizon = frame.sky_horizon_fog.rgb;
    var sky = below;
    let cirrus = frame.sky[11].z;
    if (cirrus > 0.01 && ray.y > 0.03) {
        let p = eye.xz + ray.xz * ((1400.0 - eye.y * 0.2) / ray.y) + frame.sky[18].zw * 1.6;
        let bend = sky_noise2(p * 0.0007, 41) * 2.4;
        let streaks = sky_fbm2(vec2<f32>(p.x * 0.0011 + bend, p.y * 0.0036 + bend * 0.7), 5);
        let mask = smoothstep(0.50, 0.80, streaks) * min(cirrus, 1.5) * 0.75 * smoothstep(0.03, 0.22, ray.y);
        let tint = mix(horizon * 1.15, frame.sky[1].rgb * 1.15, 0.45 * day);
        sky = mix(sky, tint, clamp(mask, 0.0, 0.92));
    }
    let density = frame.cloud_water.y;
    if (frame.cloud_water.x + rain * 0.30 <= 0.02 || density <= 0.02) { return sky; }

    if (frame.lens_style.z > 0.5) {
        let rise = frame.sky[18].x - 68.0 - eye.y;
        if (rise * ray.y > 0.0 && abs(ray.y) > 0.025) {
            let reach = rise / ray.y;
            let cell = floor((eye.xz + ray.xz * reach + frame.sky[18].zw * 0.4) / 12.0);
            let mask = step(0.82 - frame.cloud_water.x * 0.58, sky_noise2(cell / 6.0, 0));
            let cover = mask * (1.0 - smoothstep(280.0, 900.0, reach)) * (0.66 - rain * 0.35);
            sky = mix(sky, mix(vec3<f32>(0.12, 0.14, 0.21), vec3<f32>(0.79, 0.83, 0.9), day), cover);
        }
        return sky;
    }

    let base = frame.sky[18].x;
    let thickness = frame.sky[18].y;
    let slope = select(ray.y, 0.0001, abs(ray.y) < 0.0001);
    let a = (base - eye.y) / slope;
    let b = (base + thickness - eye.y) / slope;
    let enter = max(min(a, b), 0.0);
    let leave = min(max(a, b), enter + thickness * 9.0);
    if (leave <= enter || enter > 9000.0) { return sky; }
    let c = max(dot(ray, sun), 0.0);
    // Clouds take the light of the sky at night, not that of a sun below the horizon.
    let bright = mix(vec3<f32>(0.96, 0.98, 1.02), frame.sky[1].rgb * 1.42, 0.62) * day
               + frame.sky[3].rgb * (0.085 * (1.0 - day) * max(frame.sky[2].y, 0.0)) + horizon * 0.25;
    let dark = mix(zenith * 0.42 + vec3<f32>(0.05, 0.08, 0.14) * day, horizon * 0.78, 0.48);
    let silver = frame.sky[1].rgb * (pow(c, 10.0) * 0.72 * day * (1.0 - rain * 0.8));
    let strike = lightning_sky(ray, 0.0) * 0.7;
    let glow = frame.sky[9].rgb * (frame.sky[8].x * 0.035);
    let limit = cloud_threshold();
    let stride = (leave - enter) / f32(steps);
    var open = 1.0;
    var color = vec3<f32>(0.0);
    for (var i = 0; i < steps; i = i + 1) {
        let t = enter + stride * (f32(i) + jitter);
        let at = eye + ray * t;
        let u = (at.y - base) / thickness;
        let shape = cloud_shape(at.xz, 5);
        let cut = limit + abs(u - 0.22) * 0.24;
        var amount = shape - cut;
        if (amount <= 0.0) { continue; }
        amount -= (1.0 - smoothstep(0.0, 0.14, amount)) * sky_noise3(at * vec3<f32>(0.035, 0.05, 0.035)) * 0.045;
        let body = smoothstep(0.0, 0.13, amount) * density;
        if (body <= 0.001) { continue; }
        let toward_sun = cloud_shape(at.xz + sun.xz * 70.0, 3);
        let lit = clamp(0.42 + (shape - toward_sun) * 2.4 + u * 0.42 - amount * 0.9, 0.10, 1.25);
        let shade = mix(dark, bright, lit * (1.0 - rain * 0.55)) + silver * (1.0 - body * 0.6) + strike + glow;
        let stop = 1.0 - exp(-body * min(stride, 90.0) * 0.050);
        color += shade * (stop * open);
        open *= 1.0 - stop;
        if (open < 0.02) { break; }
    }
    let far = exp(-pow(enter / 4200.0, 2.0));
    return mix(sky, sky * open + color, far);
}

/// How much light passes the clouds on its way to a point of the world.
fn cloud_shadow(at: vec3<f32>, light: vec3<f32>) -> f32 {
    let strength = frame.sky[10].w;
    let density = frame.cloud_water.y;
    if (strength <= 0.0 || light.y <= 0.02 || density <= 0.02 || frame.cloud_water.x + frame.sky_zenith_rain.w * 0.30 <= 0.02) { return 1.0; }
    let vanilla = frame.lens_style.z > 0.5;
    let level = select(frame.sky[18].x + frame.sky[18].y * 0.22, frame.sky[18].x - 68.0, vanilla);
    let rise = (level - at.y) / max(light.y, 0.08);
    if (rise <= 0.0) { return 1.0; }
    let above = at.xz + light.xz * rise;
    var body = 0.0;
    if (vanilla) {
        let cell = floor((above + frame.sky[18].zw * 0.4) / 12.0);
        body = 0.45 * step(0.82 - frame.cloud_water.x * 0.58, sky_noise2(cell / 6.0, 0));
    } else {
        body = smoothstep(0.0, 0.16, cloud_shape(above, 4) - cloud_threshold()) * density;
    }
    return 1.0 - strength * (1.0 - exp(-body * 1.5));
}

/// The sky in one direction. `pixel` is the angle that one pixel covers. More `quality` takes more
/// steps, and `detail` adds what is too small to matter for diffuse light.
fn full_sky(ray: vec3<f32>, pixel: f32, quality: f32, detail: bool, jitter: f32) -> vec3<f32> {
    let zenith = frame.sky_zenith_rain.rgb;
    let horizon = frame.sky_horizon_fog.rgb;
    let up = clamp(ray.y, 0.0, 1.0);
    var sky = vec3<f32>(0.0);
    if (frame.lens_style.z > 0.5) {
        sky = mix(horizon, zenith, smoothstep(-0.08, 0.55, ray.y));
    } else {
        sky = mix(horizon, mix(horizon, zenith, 0.42), smoothstep(0.0, 0.24, up));
        sky = mix(sky, zenith, pow(up, 0.62));
        let golden = fract(frame.sky[19].z);
        // The glow is strongest where the sun sets.
        let side = 0.45 + 0.55 * pow(0.5 + 0.5 * dot(normalize(ray + vec3<f32>(0.0, 0.001, 0.0)), frame.sky[0].xyz), 2.0);
        sky += vec3<f32>(0.95, 0.34, 0.10) * (exp(-abs(ray.y) * 9.5) * golden * side * 0.62 * (1.0 - frame.sky_zenith_rain.w * 0.8));
        if (ray.y < 0.0) {
            let ground = mix(horizon * 0.90, horizon * 0.42 + zenith * 0.12, smoothstep(0.0, 0.7, -ray.y));
            sky = mix(sky, ground, smoothstep(0.0, 0.18, -ray.y));
        }
    }
    if (ray.y > -0.02) {
        sky += vec3<f32>(0.10, 0.24, 0.13) * (frame.sky[7].z * exp(-abs(ray.y - 0.13) * 7.0) * 0.10);
        if (detail) {
            sky += star_sky(ray, pixel);
        }
        sky += aurora_sky(ray, i32(mix(8.0, 30.0, quality)), jitter);
        if (detail) {
            sky += meteor_sky(ray);
        }
        sky = moon_sky(ray, sky);
    }
    sky = sun_sky(ray, sky, select(0.0, 1.0, detail));
    if (detail) {
        sky += optics_sky(ray) + lightning_sky(ray, 1.0);
    }
    sky = cloud_sky(ray, sky, i32(mix(4.0, 14.0, quality)), jitter);
    return max(sky, vec3<f32>(0.0));
}
