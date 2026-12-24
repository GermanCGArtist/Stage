//! Works out what the sky looks like at one moment and packs it for the shaders. `sky.wgsl`
//! draws the rows, and the path tracer runs a translation of the same file.

use glam::{Quat, Vec3};
use stage_types::{LookSettings, VisualStyle};

use crate::types::compute_sun_direction;

pub const SKY_ROWS: usize = 20;
pub type SkyRows = [[f32; 4]; SKY_ROWS];

const SUN_RADIUS: f32 = 0.035;
const MOON_RADIUS: f32 = 0.040;

/// The sky of one frame, and the light it casts.
#[derive(Debug, Clone, Copy)]
pub struct SkyFrame {
    pub rows: SkyRows,
    pub zenith: [f32; 3],
    pub horizon: [f32; 3],
    /// Towards the sun by day and towards the moon at night.
    pub light_dir: Vec3,
    pub light_color: [f32; 3],
    pub light_intensity: f32,
}

fn smooth(from: f32, to: f32, x: f32) -> f32 {
    let t = ((x - from) / (to - from)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn direction(elevation_deg: f32, azimuth_deg: f32) -> Vec3 {
    let (se, ce) = elevation_deg.to_radians().sin_cos();
    let (sa, ca) = azimuth_deg.to_radians().sin_cos();
    Vec3::new(ce * sa, se, -ce * ca)
}

/// Repeatable random numbers from 0 to 1.
fn random(index: i64, salt: u64) -> f32 {
    let mut x = (index as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(salt.wrapping_mul(0xD1B5_4A32_D192_ED03));
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((x ^ (x >> 31)) >> 40) as f32 / (1u64 << 24) as f32
}

struct Palette {
    zenith: Vec3,
    horizon: Vec3,
    sun: Vec3,
    sun_intensity: f32,
}

/// Sky colors by the height of the sun. Every value is continuous, so a time lapse never jumps.
fn vibrant_palette(height: f32, rain: f32) -> Palette {
    #[allow(clippy::type_complexity)]
    const STOPS: [(f32, [f32; 3], [f32; 3], [f32; 3], f32); 5] = [
        (
            -0.30,
            [0.005, 0.011, 0.036],
            [0.016, 0.026, 0.066],
            [1.0, 0.30, 0.10],
            0.0,
        ),
        (
            -0.17,
            [0.007, 0.016, 0.055],
            [0.110, 0.058, 0.080],
            [1.0, 0.32, 0.10],
            0.4,
        ),
        (
            -0.08,
            [0.012, 0.024, 0.078],
            [0.520, 0.150, 0.050],
            [1.0, 0.36, 0.12],
            1.5,
        ),
        (
            0.24,
            [0.055, 0.230, 0.680],
            [0.850, 0.560, 0.360],
            [1.0, 0.82, 0.55],
            2.87,
        ),
        (
            0.89,
            [0.038, 0.200, 0.740],
            [0.420, 0.700, 0.940],
            [1.0, 0.96, 0.88],
            3.50,
        ),
    ];
    let next = STOPS
        .iter()
        .position(|stop| height < stop.0)
        .unwrap_or(STOPS.len() - 1)
        .max(1);
    let (a, b) = (STOPS[next - 1], STOPS[next]);
    let t = ((height - a.0) / (b.0 - a.0)).clamp(0.0, 1.0);
    let mix = |a: [f32; 3], b: [f32; 3]| Vec3::from(a).lerp(b.into(), t);
    // Rain clouds are as dark as the night around them.
    let day = smooth(-0.25, 0.15, height);
    let wet = rain * 0.78;
    let overcast = |clear: Vec3, gray: Vec3| clear.lerp(clear.min(gray).lerp(gray, day), wet);
    Palette {
        zenith: overcast(mix(a.1, b.1), Vec3::new(0.13, 0.15, 0.20)),
        horizon: overcast(mix(a.2, b.2), Vec3::new(0.28, 0.32, 0.37)),
        sun: mix(a.3, b.3).lerp(Vec3::new(0.78, 0.82, 0.88), wet * 0.7),
        sun_intensity: (a.4 + (b.4 - a.4) * t) * (1.0 - wet * 0.5),
    }
}

fn vanilla_palette(height: f32, rain: f32) -> Palette {
    let day = ((height + 0.13) / 0.24).clamp(0.0, 1.0);
    let base = vibrant_palette(height, rain);
    Palette {
        zenith: Vec3::new(0.004, 0.008, 0.02)
            .lerp(Vec3::new(0.22, 0.46, 0.95), day)
            .lerp(Vec3::splat(0.20 * day), rain * 0.65),
        horizon: Vec3::new(0.009, 0.014, 0.032)
            .lerp(Vec3::new(0.56, 0.72, 0.95), day)
            .lerp(Vec3::splat(0.32 * day), rain * 0.65),
        ..base
    }
}

/// Head, tail and brightness of the shooting star of one of three independent streams.
fn meteor(per_minute: f32, time: f32, stream: u64) -> ([f32; 4], [f32; 4]) {
    let none = ([0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]);
    if per_minute <= 0.01 {
        return none;
    }
    let period = (180.0 / per_minute).max(1.2);
    let slot = (time / period).floor() as i64;
    let value = |n: u64| random(slot, stream * 16 + n);
    let life = 0.45 + 0.6 * value(0);
    let age = (time - slot as f32 * period - value(1) * (period - life).max(0.0)) / life;
    if !(0.0..1.0).contains(&age) {
        return none;
    }
    let start = direction(28.0 + 50.0 * value(2), 360.0 * value(3));
    let side = start.cross(Vec3::Y).normalize_or(Vec3::X);
    let down = side.cross(start) * -1.0;
    let way = (down * (0.4 + 0.6 * value(4)) + side * (value(5) * 2.0 - 1.0)).normalize_or(down);
    let length = 0.25 + 0.35 * value(6);
    let at = |x: f32| (start + way * length * x.clamp(0.0, 1.0)).normalize_or(start);
    let glow = smooth(0.0, 0.15, age) * (1.0 - smooth(0.7, 1.0, age)) * (0.5 + 1.5 * value(7));
    let head = at(age);
    let tail = at(age - 0.35);
    (
        [head.x, head.y, head.z, glow],
        [tail.x, tail.y, tail.z, 0.0],
    )
}

/// Brightness, direction and shape of a lightning strike.
fn lightning(per_minute: f32, time: f32) -> (f32, f32, f32) {
    if per_minute <= 0.01 {
        return (0.0, 0.0, 0.0);
    }
    let period = (60.0 / per_minute).max(0.8);
    let slot = (time / period).floor() as i64;
    let age = time - slot as f32 * period - random(slot, 91) * (period - 0.7).max(0.0);
    let mut flash = 0.0f32;
    // A strike flickers a few times along the same channel.
    for pulse in 0..3u64 {
        let start = pulse as f32 * (0.09 + 0.08 * random(slot, 92 + pulse));
        if age >= start {
            flash += (-(age - start) * 14.0).exp() * (1.0 - 0.25 * pulse as f32);
        }
    }
    let azimuth = random(slot, 97) * std::f32::consts::TAU;
    let seed = (random(slot, 98) * 512.0).floor();
    (if age < 0.0 { 0.0 } else { flash.min(1.4) }, azimuth, seed)
}

pub fn sky_frame(look: &LookSettings, time: f32) -> SkyFrame {
    let sky = &look.sky;
    let vanilla = look.style == VisualStyle::Vanilla;
    let sun = compute_sun_direction(look);
    let rain = look.weather_rain.clamp(0.0, 1.0);
    let height = sun.y.clamp(-1.0, 1.0);

    let eclipse = sky.eclipse.clamp(0.0, 1.0);
    // Daylight only fades noticeably once most of the sun is covered.
    let totality = smooth(0.55, 1.0, eclipse);
    let day = smooth(-0.12, 0.12, height);
    let daylight = 1.0 - totality * 0.94 * day;
    let clear = 1.0 - rain;
    let night = smooth(0.06, -0.26, height)
        .max(sky.night_by_day.clamp(0.0, 1.0))
        .max(totality * 0.55);

    let mut palette = if vanilla {
        vanilla_palette(height, rain)
    } else {
        vibrant_palette(height, rain)
    };
    palette.zenith *= daylight;
    palette.horizon *= 1.0 - totality * 0.80 * day;
    palette.sun_intensity *= 1.0 - totality * 0.97 * day;

    let moon = if sky.custom_moon {
        direction(sky.moon_elevation_deg, sky.moon_azimuth_deg)
    } else {
        -sun
    };
    let (phase_sin, phase_cos) = (sky.moon_phase * std::f32::consts::TAU).sin_cos();
    let moon_color = Vec3::from(sky.moon_color);
    // A pale moon stays visible by day.
    let moon_seen = sky.moon.max(0.0) * clear * (0.12 + 0.88 * night);
    let lit_part = (1.0 - phase_cos) * 0.5;
    let moon_light = 0.42 * sky.moon.max(0.0) * sky.moonlight.max(0.0) * lit_part;

    let (flash, flash_azimuth, flash_seed) = lightning(sky.lightning, time);
    let flash_light = Vec3::new(0.50, 0.58, 0.80) * flash * 0.14;

    // The aurora also lights the landscape a little.
    let aurora = sky.aurora.max(0.0) * night * (1.0 - rain * 0.9);
    let aurora_light = Vec3::from(sky.aurora_low_color) * aurora * sky.aurora_coverage * 0.022;
    let zenith = palette.zenith + flash_light + aurora_light;
    let horizon = palette.horizon + flash_light * 0.8 + aurora_light * 0.5;

    // Light comes from the sun until it has set and faded, and from the moon after that.
    let sun_fade = smooth(-0.07, 0.02, height);
    let moon_fade = smooth(-0.07, -0.26, height);
    let by_moon = !vanilla && height < -0.07;
    let (light_dir, light_color, light_intensity) = if by_moon {
        let strength = moon_light * moon_fade * (1.0 - rain * 0.85) * smooth(-0.02, 0.12, moon.y);
        // Several effects use the color without the intensity, so the color itself is dim.
        (moon, moon_color * 0.15, strength / 0.15)
    } else if vanilla {
        (sun, palette.sun, palette.sun_intensity)
    } else {
        (sun, palette.sun, palette.sun_intensity * sun_fade)
    };

    // The stars turn around a point 48 degrees above the northern horizon once a day.
    let pole = direction(48.0, 0.0);
    let turn = look.time_of_day / 24.0 * 360.0 + sky.star_rotation_deg;
    let rotation = Quat::from_axis_angle(pole, turn.to_radians());

    let wind = look.wind.direction_deg.to_radians();
    let drift = time * sky.cloud_speed * (2.0 + 6.0 * look.wind.strength.max(0.0));
    let golden = smooth(0.38, -0.04, height) * smooth(-0.24, -0.04, height) * (1.0 - totality);
    // Vanilla nights only have stars and the moon unless more is asked for.
    let extras = if vanilla { 0.0 } else { night * clear };
    let coverage = look.cloud_coverage.clamp(0.0, 1.0);
    let cirrus = sky
        .cirrus
        .max(0.0)
        .max(if vanilla { 0.0 } else { coverage * 0.36 });
    let aurora_azimuth = sky.aurora_direction_deg.to_radians();
    let meteors = [0, 1, 2].map(|stream| meteor(sky.meteors, time, stream));
    let meteor_gain = night * clear;
    let head = |i: usize| {
        let [x, y, z, w] = meteors[i].0;
        [x, y, z, w * meteor_gain]
    };
    let row = |v: Vec3, w: f32| [v.x, v.y, v.z, w];

    let rows = [
        row(sun, SUN_RADIUS * sky.sun_size.clamp(0.1, 20.0)),
        row(palette.sun, smooth(-0.14, 0.10, height)),
        row(moon, MOON_RADIUS * sky.moon_size.clamp(0.1, 20.0)),
        row(moon_color * moon_seen, moon_seen),
        [phase_sin, -phase_cos, eclipse, sky.halo.max(0.0) * clear],
        rotation.to_array(),
        [
            sky.stars.max(0.0) * night * clear,
            sky.star_density.clamp(0.0, 1.0),
            sky.star_size.clamp(0.2, 8.0),
            sky.twinkle.clamp(0.0, 1.0),
        ],
        [
            sky.milky_way.max(0.0) * extras,
            sky.planets.max(0.0) * extras,
            sky.airglow.max(0.0) * extras,
            night,
        ],
        [
            aurora,
            sky.aurora_coverage.clamp(0.0, 1.0),
            time * sky.aurora_speed,
            sky.aurora_rays.clamp(0.0, 1.0),
        ],
        row(
            sky.aurora_low_color.into(),
            sky.aurora_height.clamp(0.1, 4.0),
        ),
        row(
            sky.aurora_high_color.into(),
            sky.cloud_shadows.clamp(0.0, 1.0),
        ),
        [
            aurora_azimuth.sin(),
            -aurora_azimuth.cos(),
            cirrus,
            sky.rainbow.max(0.0),
        ],
        head(0),
        meteors[0].1,
        head(1),
        meteors[1].1,
        head(2),
        meteors[2].1,
        [
            sky.cloud_height,
            sky.cloud_thickness.clamp(8.0, 600.0),
            wind.sin() * drift,
            -wind.cos() * drift,
        ],
        [flash, flash_azimuth, flash_seed + golden.min(0.999), time],
    ];
    SkyFrame {
        rows,
        zenith: zenith.to_array(),
        horizon: horizon.to_array(),
        light_dir,
        light_color: light_color.to_array(),
        light_intensity,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use stage_types::{LookPresetKind, SkyPreset};

    fn look(hours: f32) -> LookSettings {
        LookSettings {
            time_of_day: hours,
            weather_rain: 0.0,
            ..LookSettings::from_preset(LookPresetKind::CinematicVibrant)
        }
    }

    #[test]
    fn a_day_passes_without_jumps() {
        for rain in [0.0, 1.0] {
            let mut look = look(0.0);
            look.weather_rain = rain;
            let mut at = |step: i32| {
                look.time_of_day = step as f32 / 360.0;
                let sky = sky_frame(&look, 0.0);
                let light = Vec3::from(sky.light_color) * sky.light_intensity;
                [Vec3::from(sky.zenith), Vec3::from(sky.horizon), light]
            };
            // Ten seconds of the day at a time. A sunrise changes by up to 0.02, a jump by more.
            let mut before = at(0);
            for step in 1..=24 * 360 {
                let now = at(step);
                for (a, b) in before.iter().zip(now) {
                    let change = (*a - b).abs().max_element();
                    assert!(change < 0.03, "{} h: {a} {b}", step as f32 / 360.0);
                }
                before = now;
            }
        }
    }

    #[test]
    fn the_moon_lights_the_night_according_to_its_phase() {
        let mut night = look(0.0);
        let full = sky_frame(&night, 0.0);
        assert!(full.light_dir.y > 0.5 && full.light_intensity > 2.0);
        assert!(full.light_color[2] < 0.2);
        night.sky.moon_phase = 0.0;
        assert!(sky_frame(&night, 0.0).light_intensity < 1e-4);
        assert!(sky_frame(&look(12.0), 0.0).light_intensity > 3.0);
    }

    #[test]
    fn stars_wait_for_the_night_unless_asked() {
        let stars = |look: &LookSettings| sky_frame(look, 0.0).rows[6][0];
        let mut noon = look(12.0);
        assert_eq!(stars(&noon), 0.0);
        noon.sky.night_by_day = 1.0;
        assert_eq!(stars(&noon), 1.0);
        assert_eq!(stars(&look(0.0)), 1.0);
    }

    #[test]
    fn meteors_and_lightning_come_at_the_chosen_rate_and_repeat_exactly() {
        let mut night = look(0.0);
        night.sky = SkyPreset::MeteorShower.settings();
        night.sky.lightning = 12.0;
        let (mut seen, mut strikes) = (0, 0);
        let mut last = [0.0f32; 4];
        for step in 0..6000 {
            let time = step as f32 * 0.02;
            let rows = sky_frame(&night, time).rows;
            assert_eq!(rows, sky_frame(&night, time).rows);
            assert!(rows.iter().flatten().all(|value| value.is_finite()));
            let now = [rows[12][3], rows[14][3], rows[16][3], rows[19][0]];
            seen += (0..3).filter(|&i| now[i] > 0.0 && last[i] == 0.0).count();
            strikes += usize::from(now[3] > 0.5 && last[3] <= 0.01);
            last = now;
        }
        assert!((70..=82).contains(&seen), "{seen} meteors in two minutes");
        assert!(
            (18..=26).contains(&strikes),
            "{strikes} strikes in two minutes"
        );
    }
}
