//! Deterministic, time-driven world-space particle generator emitting `EntityVertex`-compatible
//! quads for rain, snow, embers, fireflies, ambient dust, falling leaves, and rain splashes.

use glam::Vec3;
use stage_types::{ParticleSettings, WeatherKind, WeatherSettings, WindSettings};

use crate::entities::{DAYLIGHT, ENTITY_UNTEXTURED_LAYER, EntityVertex};

/// Maximum particle count permitted regardless of user settings.
pub const MAX_PARTICLE_CAP: u32 = 120_000;

/// Nearby world-space anchor hints sampled from loaded chunks around the camera so
/// leaves only fall from trees, embers only rise from torches/lava, and fireflies
/// only hover over land/foliage instead of open ocean.
#[derive(Debug, Clone, Default)]
pub struct ParticleContext {
    pub leaf_anchors: Vec<[f32; 3]>,
    pub emissive_anchors: Vec<[f32; 3]>,
    pub land_anchors: Vec<[f32; 3]>,
    pub has_land: bool,
    pub has_water: bool,
}

/// Generated world-space particle billboard mesh ready for raster or path-traced upload.
#[derive(Debug, Clone, Default)]
pub struct ParticleMesh {
    pub vertices: Vec<EntityVertex>,
    pub indices: Vec<u32>,
    /// Per-vertex emissive flag (`1` = HDR emissive fleck/orb, `0` = lit/translucent).
    /// Always matches `vertices.len()`.
    pub emissive_flags: Vec<u8>,
    /// Number of particle quads emitted.
    pub particle_count: usize,
}

impl ParticleMesh {
    pub fn is_empty(&self) -> bool {
        self.particle_count == 0
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn rand01(seed: u64, channel: u64) -> f32 {
    let h = splitmix64(seed ^ channel.wrapping_mul(0xD6E8_FEB8_6659_FD93));
    ((h >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
}

#[inline]
fn wrap_centered(value: f32, center: f32, span: f32) -> f32 {
    let half = span * 0.5;
    let rel = (value - center + half).rem_euclid(span);
    center - half + rel
}

#[inline]
fn wind_vector(wind: &WindSettings, time_secs: f32, phase: f32) -> Vec3 {
    let rad = wind.direction_deg.to_radians();
    let base_dir = Vec3::new(rad.sin(), 0.0, -rad.cos());
    let gust = 1.0
        + wind.gustiness.clamp(0.0, 2.0)
            * 0.5
            * (time_secs * 1.15 + phase * std::f32::consts::TAU).sin();
    base_dir * (wind.strength.max(0.0) * gust)
}

#[allow(clippy::too_many_arguments)]
fn push_quad(
    mesh: &mut ParticleMesh,
    center: Vec3,
    axis_u: Vec3,
    axis_v: Vec3,
    normal: Vec3,
    color: [f32; 4],
    emissive: bool,
) {
    let base = mesh.vertices.len() as u32;
    let p0 = center - axis_u - axis_v;
    let p1 = center + axis_u - axis_v;
    let p2 = center + axis_u + axis_v;
    let p3 = center - axis_u + axis_v;
    let n = normal.to_array();
    let flag = u8::from(emissive);

    for (pos, uv) in [
        (p0, [0.0, 0.0]),
        (p1, [1.0, 0.0]),
        (p2, [1.0, 1.0]),
        (p3, [0.0, 1.0]),
    ] {
        mesh.vertices.push(EntityVertex {
            pos: pos.to_array(),
            normal: n,
            uv,
            color,
            skin_layer: ENTITY_UNTEXTURED_LAYER,
            light: DAYLIGHT,
        });
        mesh.emissive_flags.push(flag);
    }
    mesh.indices
        .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    mesh.particle_count += 1;
}

/// Builds a deterministic, camera-centered world-space particle mesh covering all 7 particle
/// types: rain streaks, snowflakes, embers, fireflies, ambient dust/spores, falling leaves,
/// and rain splashes.
pub fn build_particle_mesh(
    camera_pos: [f32; 3],
    camera_right: [f32; 3],
    camera_up: [f32; 3],
    time_secs: f32,
    weather: &WeatherSettings,
    wind: &WindSettings,
    settings: &ParticleSettings,
) -> ParticleMesh {
    build_particle_mesh_with_context(
        camera_pos,
        camera_right,
        camera_up,
        time_secs,
        weather,
        wind,
        settings,
        None,
    )
}

/// Builds a deterministic, context-aware world-space particle mesh.
/// When `context` is provided:
/// - **Leaves** spawn only around nearby leaf block anchors (0 if no trees nearby).
/// - **Embers** spawn only around nearby emissive block anchors (0 if no torches/lava nearby).
/// - **Fireflies** spawn only over land/foliage (0 over open ocean).
/// - Rain, snow, splashes, and dust remain weather-aware.
#[allow(clippy::too_many_arguments)]
pub fn build_particle_mesh_with_context(
    camera_pos: [f32; 3],
    camera_right: [f32; 3],
    camera_up: [f32; 3],
    time_secs: f32,
    weather: &WeatherSettings,
    wind: &WindSettings,
    settings: &ParticleSettings,
    context: Option<&ParticleContext>,
) -> ParticleMesh {
    let mut mesh = ParticleMesh::default();
    let density = settings.density.clamp(0.0, 5.0);
    let cap = settings.max_particles.min(MAX_PARTICLE_CAP) as usize;
    if !settings.enabled || density <= 0.0 || cap == 0 {
        return mesh;
    }

    let cam = Vec3::from_array(camera_pos);
    let right = Vec3::from_array(camera_right).normalize_or_zero();
    let right = if right.length_squared() < 1e-6 {
        Vec3::X
    } else {
        right
    };
    let up = Vec3::from_array(camera_up).normalize_or_zero();
    let up = if up.length_squared() < 1e-6 {
        Vec3::Y
    } else {
        up
    };
    let view_normal = right.cross(up).normalize_or_zero();
    let t = time_secs.max(0.0);

    let weather_i = weather.intensity.clamp(0.0, 2.0);
    let is_rain = matches!(weather.kind, WeatherKind::Rain | WeatherKind::Storm) && weather_i > 0.0;
    let is_storm = matches!(weather.kind, WeatherKind::Storm) && weather_i > 0.0;
    let is_snow = matches!(weather.kind, WeatherKind::Snow) && weather_i > 0.0;

    let storm_boost = if is_storm { 1.45 } else { 1.0 };

    let allow_embers = context.is_none_or(|c| !c.emissive_anchors.is_empty());
    let allow_fireflies = context.is_none_or(|c| c.has_land || !c.leaf_anchors.is_empty());
    let allow_leaves = context.is_none_or(|c| !c.leaf_anchors.is_empty());

    // Base per-type counts at density = 1.0 (before cap scaling).
    let mut desired = [
        // 0: rain streaks
        if is_rain {
            (4200.0 * settings.rain.max(0.0) * weather_i * storm_boost * density).round() as usize
        } else {
            0
        },
        // 1: snowflakes
        if is_snow {
            (2800.0 * settings.snow.max(0.0) * weather_i * density).round() as usize
        } else {
            0
        },
        // 2: torch/lava embers & sparks (only when emissive blocks exist nearby)
        if allow_embers {
            (260.0 * settings.embers.max(0.0) * density).round() as usize
        } else {
            0
        },
        // 3: fireflies (only over land/foliage, never open ocean)
        if allow_fireflies {
            (160.0 * settings.fireflies.max(0.0) * density).round() as usize
        } else {
            0
        },
        // 4: ambient dust / spores
        (520.0 * settings.dust.max(0.0) * density).round() as usize,
        // 5: falling leaves (only when leaf blocks exist nearby)
        if allow_leaves {
            (220.0 * settings.leaves.max(0.0) * density).round() as usize
        } else {
            0
        },
        // 6: rain splashes
        if is_rain {
            (1100.0 * settings.splashes.max(0.0) * weather_i * storm_boost * density).round()
                as usize
        } else {
            0
        },
    ];

    let total_desired: usize = desired.iter().sum();
    if total_desired == 0 {
        return mesh;
    }

    if total_desired > cap {
        let scale = cap as f64 / total_desired as f64;
        let mut allocated = 0usize;
        for count in &mut desired {
            let scaled = ((*count as f64) * scale).floor() as usize;
            *count = scaled;
            allocated += scaled;
        }
        // Distribute remaining slots deterministically to non-zero buckets.
        let mut rem = cap.saturating_sub(allocated);
        for count in &mut desired {
            if rem == 0 {
                break;
            }
            if *count > 0 {
                *count += 1;
                rem -= 1;
            }
        }
    }

    let final_total: usize = desired.iter().sum::<usize>().min(cap);
    mesh.vertices.reserve(final_total * 4);
    mesh.indices.reserve(final_total * 6);
    mesh.emissive_flags.reserve(final_total * 4);

    // 0: Rain streaks (wind-tilted elongated ribbons)
    for i in 0..desired[0] {
        if mesh.particle_count >= cap {
            break;
        }
        let seed = splitmix64(0x0100_0000_0000_0001 ^ (i as u64));
        let w = wind_vector(wind, t, rand01(seed, 5));
        let speed = 22.0 + rand01(seed, 4) * 14.0 * storm_boost;
        let bx = (rand01(seed, 1) - 0.5) * 64.0 + w.x * 11.0 * t;
        let bz = (rand01(seed, 2) - 0.5) * 64.0 + w.z * 11.0 * t;
        let by = rand01(seed, 3) * 38.0 - speed * t;
        let pos = Vec3::new(
            wrap_centered(bx, cam.x, 64.0),
            wrap_centered(by, cam.y + 4.0, 38.0),
            wrap_centered(bz, cam.z, 64.0),
        );
        let vel_dir = Vec3::new(w.x * 11.0, -speed, w.z * 11.0).normalize_or_zero();
        let streak_len = (0.65 + rand01(seed, 6) * 0.65) * if is_storm { 1.35 } else { 1.0 };
        let side = vel_dir.cross(view_normal).normalize_or_zero();
        let side = if side.length_squared() < 1e-5 {
            right
        } else {
            side
        };
        let alpha = (0.32 + rand01(seed, 7) * 0.28).min(0.85);
        push_quad(
            &mut mesh,
            pos,
            side * 0.018,
            -vel_dir * (streak_len * 0.5),
            view_normal,
            [0.68, 0.78, 0.94, alpha],
            false,
        );
    }

    // 1: Snowflakes (drifting soft quads)
    for i in 0..desired[1] {
        if mesh.particle_count >= cap {
            break;
        }
        let seed = splitmix64(0x0200_0000_0000_0002 ^ (i as u64));
        let phase = rand01(seed, 5);
        let w = wind_vector(wind, t, phase);
        let fall = 1.4 + rand01(seed, 4) * 1.6;
        let sway = (t * (0.9 + phase * 1.1) + phase * std::f32::consts::TAU).sin() * 1.2;
        let bx = (rand01(seed, 1) - 0.5) * 56.0 + w.x * 3.8 * t + sway;
        let bz = (rand01(seed, 2) - 0.5) * 56.0 + w.z * 3.8 * t + sway * 0.6;
        let by = rand01(seed, 3) * 32.0 - fall * t;
        let pos = Vec3::new(
            wrap_centered(bx, cam.x, 56.0),
            wrap_centered(by, cam.y + 3.0, 32.0),
            wrap_centered(bz, cam.z, 56.0),
        );
        let size = 0.055 + rand01(seed, 6) * 0.07;
        push_quad(
            &mut mesh,
            pos,
            right * size,
            up * size,
            view_normal,
            [0.95, 0.97, 1.0, 0.85],
            false,
        );
    }

    // 2: Torch / lava embers & sparks (rising warm glowing flecks anchored to nearby emissive blocks)
    for i in 0..desired[2] {
        if mesh.particle_count >= cap {
            break;
        }
        let seed = splitmix64(0x0300_0000_0000_0003 ^ (i as u64));
        let phase = rand01(seed, 5);
        let w = wind_vector(wind, t, phase);
        let rise = 1.8 + rand01(seed, 4) * 2.4;
        let flutter = (t * 3.4 + phase * 12.566).sin() * 0.45;
        let pos = if let Some(ctx) = context
            && !ctx.emissive_anchors.is_empty()
        {
            let anchor_idx = (splitmix64(seed ^ 0xA11CE) as usize) % ctx.emissive_anchors.len();
            let a = ctx.emissive_anchors[anchor_idx];
            let life = (t * (0.45 + rand01(seed, 8) * 0.35) + phase).fract();
            let height = life * (2.6 + rise * 0.9);
            Vec3::new(
                a[0] + (rand01(seed, 1) - 0.5) * 1.1 + w.x * 0.85 * life + flutter * 0.6,
                a[1] + 0.15 + height,
                a[2] + (rand01(seed, 2) - 0.5) * 1.1 + w.z * 0.85 * life - flutter * 0.45,
            )
        } else {
            let bx = (rand01(seed, 1) - 0.5) * 44.0 + w.x * 2.2 * t + flutter;
            let bz = (rand01(seed, 2) - 0.5) * 44.0 + w.z * 2.2 * t - flutter * 0.7;
            let by = rand01(seed, 3) * 22.0 + rise * t;
            Vec3::new(
                wrap_centered(bx, cam.x, 44.0),
                wrap_centered(by, cam.y + 1.0, 22.0),
                wrap_centered(bz, cam.z, 44.0),
            )
        };
        let size = 0.032 + rand01(seed, 6) * 0.038;
        let heat = rand01(seed, 7);
        let hdr = 2.6 + heat * 2.2;
        push_quad(
            &mut mesh,
            pos,
            right * size,
            up * (size * 1.35),
            view_normal,
            [hdr, hdr * (0.42 + heat * 0.25), hdr * 0.08, 0.95],
            true,
        );
    }

    // 3: Fireflies (slowly bobbing warm-green/amber glowing orbs over land/foliage)
    for i in 0..desired[3] {
        if mesh.particle_count >= cap {
            break;
        }
        let seed = splitmix64(0x0400_0000_0000_0004 ^ (i as u64));
        let phase = rand01(seed, 5) * std::f32::consts::TAU;
        let orbit_r = 0.6 + rand01(seed, 4) * 1.8;
        let pos = if let Some(ctx) = context {
            let pool = if !ctx.land_anchors.is_empty() {
                &ctx.land_anchors
            } else {
                &ctx.leaf_anchors
            };
            if !pool.is_empty() {
                let anchor_idx = (splitmix64(seed ^ 0x00F1_F1E5) as usize) % pool.len();
                let a = pool[anchor_idx];
                Vec3::new(
                    a[0] + (rand01(seed, 1) - 0.5) * 4.5 + (t * 0.55 + phase).cos() * orbit_r,
                    a[1] + 0.6 + rand01(seed, 3) * 3.8 + (t * 1.1 + phase).sin() * 0.55,
                    a[2] + (rand01(seed, 2) - 0.5) * 4.5 + (t * 0.43 + phase * 1.3).sin() * orbit_r,
                )
            } else {
                let bx = (rand01(seed, 1) - 0.5) * 48.0 + (t * 0.55 + phase).cos() * orbit_r;
                let bz = (rand01(seed, 2) - 0.5) * 48.0 + (t * 0.43 + phase * 1.3).sin() * orbit_r;
                let by = (rand01(seed, 3) - 0.35) * 16.0 + (t * 1.1 + phase).sin() * 0.65;
                Vec3::new(
                    wrap_centered(bx, cam.x, 48.0),
                    wrap_centered(by, cam.y - 1.5, 16.0),
                    wrap_centered(bz, cam.z, 48.0),
                )
            }
        } else {
            let bx = (rand01(seed, 1) - 0.5) * 48.0 + (t * 0.55 + phase).cos() * orbit_r;
            let bz = (rand01(seed, 2) - 0.5) * 48.0 + (t * 0.43 + phase * 1.3).sin() * orbit_r;
            let by = (rand01(seed, 3) - 0.35) * 16.0 + (t * 1.1 + phase).sin() * 0.65;
            Vec3::new(
                wrap_centered(bx, cam.x, 48.0),
                wrap_centered(by, cam.y - 1.5, 16.0),
                wrap_centered(bz, cam.z, 48.0),
            )
        };
        let pulse = 0.35 + 0.65 * (0.5 + 0.5 * (t * (1.8 + rand01(seed, 6)) + phase).sin());
        let size = 0.055 + rand01(seed, 7) * 0.04;
        let tint = rand01(seed, 8);
        let hdr = 2.0 * pulse;
        push_quad(
            &mut mesh,
            pos,
            right * size,
            up * size,
            view_normal,
            [hdr * (0.78 + 0.22 * tint), hdr * 1.0, hdr * 0.22, pulse],
            true,
        );
    }

    // 4: Ambient dust / spores (soft drifting motes)
    for i in 0..desired[4] {
        if mesh.particle_count >= cap {
            break;
        }
        let seed = splitmix64(0x0500_0000_0000_0005 ^ (i as u64));
        let phase = rand01(seed, 5) * std::f32::consts::TAU;
        let w = wind_vector(wind, t, rand01(seed, 6));
        let bx = (rand01(seed, 1) - 0.5) * 38.0 + w.x * 0.9 * t + (t * 0.35 + phase).sin() * 0.8;
        let bz = (rand01(seed, 2) - 0.5) * 38.0 + w.z * 0.9 * t + (t * 0.28 + phase).cos() * 0.8;
        let by = (rand01(seed, 3) - 0.5) * 18.0 + (t * 0.42 + phase).sin() * 0.55;
        let pos = Vec3::new(
            wrap_centered(bx, cam.x, 38.0),
            wrap_centered(by, cam.y, 18.0),
            wrap_centered(bz, cam.z, 38.0),
        );
        let size = 0.025 + rand01(seed, 4) * 0.03;
        push_quad(
            &mut mesh,
            pos,
            right * size,
            up * size,
            view_normal,
            [0.92, 0.88, 0.78, 0.28],
            false,
        );
    }

    // 5: Falling leaves (tumbling wind-blown quads anchored to nearby leaf blocks)
    for i in 0..desired[5] {
        if mesh.particle_count >= cap {
            break;
        }
        let seed = splitmix64(0x0600_0000_0000_0006 ^ (i as u64));
        let phase = rand01(seed, 5) * std::f32::consts::TAU;
        let w = wind_vector(wind, t, rand01(seed, 6));
        let fall = 0.9 + rand01(seed, 4) * 1.1;
        let spin = t * (1.8 + rand01(seed, 7) * 2.2) + phase;
        let sway = spin.sin() * 1.35;
        let pos = if let Some(ctx) = context
            && !ctx.leaf_anchors.is_empty()
        {
            let anchor_idx = (splitmix64(seed ^ 0x1EAF) as usize) % ctx.leaf_anchors.len();
            let a = ctx.leaf_anchors[anchor_idx];
            let life = (t * (0.14 + rand01(seed, 8) * 0.12) + rand01(seed, 3)).fract();
            Vec3::new(
                a[0] + (rand01(seed, 1) - 0.5) * 2.8 + w.x * 3.2 * life + sway * 0.65,
                a[1] + 0.2 - life * (4.5 + fall * 3.5),
                a[2] + (rand01(seed, 2) - 0.5) * 2.8 + w.z * 3.2 * life + sway * 0.35,
            )
        } else {
            let bx = (rand01(seed, 1) - 0.5) * 48.0 + w.x * 4.2 * t + sway;
            let bz = (rand01(seed, 2) - 0.5) * 48.0 + w.z * 4.2 * t + sway * 0.5;
            let by = rand01(seed, 3) * 24.0 - fall * t;
            Vec3::new(
                wrap_centered(bx, cam.x, 48.0),
                wrap_centered(by, cam.y + 2.0, 24.0),
                wrap_centered(bz, cam.z, 48.0),
            )
        };
        let s = spin.sin();
        let c = spin.cos();
        let leaf_u = (right * c + up * s) * 0.14;
        let leaf_v = (-right * s + up * c) * 0.085;
        let shade = rand01(seed, 8);
        let color = if shade < 0.55 {
            [0.34 + shade * 0.25, 0.52 + shade * 0.18, 0.18, 0.92]
        } else {
            [0.72, 0.44 + (shade - 0.55) * 0.35, 0.14, 0.92]
        };
        push_quad(&mut mesh, pos, leaf_u, leaf_v, view_normal, color, false);
    }

    // 6: Water splashes (low-altitude mist/splash specks during rain/storm)
    for i in 0..desired[6] {
        if mesh.particle_count >= cap {
            break;
        }
        let seed = splitmix64(0x0700_0000_0000_0007 ^ (i as u64));
        let life = (t * 2.8 + rand01(seed, 4)).fract();
        let bx = (rand01(seed, 1) - 0.5) * 52.0;
        let bz = (rand01(seed, 2) - 0.5) * 52.0;
        let by = (cam.y - 6.0) + (life * (1.0 - life) * 4.0) * (0.45 + rand01(seed, 3) * 0.9);
        let pos = Vec3::new(
            wrap_centered(bx, cam.x, 52.0),
            by,
            wrap_centered(bz, cam.z, 52.0),
        );
        let fade = 1.0 - life;
        let size = (0.04 + rand01(seed, 5) * 0.06) * (0.6 + life * 0.8);
        push_quad(
            &mut mesh,
            pos,
            right * size,
            up * (size * 0.65),
            view_normal,
            [0.78, 0.86, 0.96, 0.45 * fade],
            false,
        );
    }

    mesh
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_weather(kind: WeatherKind, intensity: f32) -> WeatherSettings {
        WeatherSettings {
            kind,
            intensity,
            wetness: intensity,
            puddle_coverage: 0.4,
        }
    }

    #[test]
    fn particle_generation_is_deterministic() {
        let weather = test_weather(WeatherKind::Rain, 0.8);
        let wind = WindSettings::default();
        let settings = ParticleSettings {
            enabled: true,
            ..Default::default()
        };
        let a = build_particle_mesh(
            [10.0, 72.0, -5.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            3.25,
            &weather,
            &wind,
            &settings,
        );
        let b = build_particle_mesh(
            [10.0, 72.0, -5.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            3.25,
            &weather,
            &wind,
            &settings,
        );
        assert!(a.particle_count > 0);
        assert_eq!(a.particle_count, b.particle_count);
        assert_eq!(a.vertices.len(), b.vertices.len());
        assert_eq!(a.indices, b.indices);
        assert_eq!(a.emissive_flags, b.emissive_flags);
        for (va, vb) in a.vertices.iter().zip(b.vertices.iter()) {
            assert_eq!(va.pos, vb.pos);
            assert_eq!(va.color, vb.color);
        }
    }

    #[test]
    fn zero_particles_when_disabled_or_zero_density_or_zero_cap() {
        let weather = test_weather(WeatherKind::Storm, 1.0);
        let wind = WindSettings::default();

        let disabled = ParticleSettings {
            enabled: false,
            ..Default::default()
        };
        assert!(
            build_particle_mesh(
                [0.0, 64.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                1.0,
                &weather,
                &wind,
                &disabled
            )
            .is_empty()
        );

        let zero_density = ParticleSettings {
            density: 0.0,
            ..Default::default()
        };
        assert!(
            build_particle_mesh(
                [0.0, 64.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                1.0,
                &weather,
                &wind,
                &zero_density
            )
            .is_empty()
        );

        let zero_cap = ParticleSettings {
            max_particles: 0,
            ..Default::default()
        };
        assert!(
            build_particle_mesh(
                [0.0, 64.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                1.0,
                &weather,
                &wind,
                &zero_cap
            )
            .is_empty()
        );
    }

    #[test]
    fn particle_count_scales_with_density_and_respects_cap() {
        let weather = test_weather(WeatherKind::Snow, 0.9);
        let wind = WindSettings::default();

        let d1 = ParticleSettings {
            enabled: true,
            density: 1.0,
            ..Default::default()
        };
        let d2 = ParticleSettings {
            enabled: true,
            density: 2.0,
            ..Default::default()
        };

        let m1 = build_particle_mesh(
            [0.0, 70.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            2.0,
            &weather,
            &wind,
            &d1,
        );
        let m2 = build_particle_mesh(
            [0.0, 70.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            2.0,
            &weather,
            &wind,
            &d2,
        );
        assert!(
            m2.particle_count > m1.particle_count,
            "Expected 2.0x density ({}) > 1.0x density ({})",
            m2.particle_count,
            m1.particle_count
        );

        let capped = ParticleSettings {
            enabled: true,
            density: 5.0,
            max_particles: 512,
            ..Default::default()
        };
        let mc = build_particle_mesh(
            [0.0, 70.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            2.0,
            &weather,
            &wind,
            &capped,
        );
        assert!(
            mc.particle_count <= 512,
            "Expected particle_count ({}) <= cap (512)",
            mc.particle_count
        );
        assert_eq!(mc.vertices.len(), mc.particle_count * 4);
        assert_eq!(mc.indices.len(), mc.particle_count * 6);
        assert_eq!(mc.emissive_flags.len(), mc.vertices.len());
    }

    #[test]
    fn embers_and_fireflies_emit_emissive_vertices_and_valid_indices() {
        let weather = test_weather(WeatherKind::Clear, 0.0);
        let wind = WindSettings::default();
        let settings = ParticleSettings {
            enabled: true,
            ..Default::default()
        };
        let mesh = build_particle_mesh(
            [0.0, 68.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            4.5,
            &weather,
            &wind,
            &settings,
        );
        assert!(mesh.particle_count > 0);
        assert!(mesh.emissive_flags.contains(&1));
        assert!(mesh.emissive_flags.contains(&0));
        assert!(
            mesh.indices
                .iter()
                .all(|&idx| (idx as usize) < mesh.vertices.len())
        );
        assert!(
            mesh.vertices
                .iter()
                .all(|v| v.pos.iter().all(|c| c.is_finite()))
        );
    }

    #[test]
    fn context_aware_particles_respect_empty_ocean_vs_forest_and_torches() {
        let weather = test_weather(WeatherKind::Clear, 0.0);
        let wind = WindSettings::default();
        let settings = ParticleSettings {
            enabled: true,
            dust: 0.0,
            ..Default::default()
        };

        // Open ocean: no leaves, no emissive blocks, no land -> 0 particles!
        let ocean = ParticleContext {
            has_water: true,
            ..Default::default()
        };
        let ocean_mesh = build_particle_mesh_with_context(
            [0.0, 64.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            2.0,
            &weather,
            &wind,
            &settings,
            Some(&ocean),
        );
        assert_eq!(ocean_mesh.particle_count, 0);

        // Forest with torches: emits leaves, embers, and fireflies near anchors!
        let forest = ParticleContext {
            leaf_anchors: vec![[5.0, 74.0, 5.0]],
            emissive_anchors: vec![[-3.0, 66.0, 2.0]],
            land_anchors: vec![[0.0, 64.0, 0.0]],
            has_land: true,
            has_water: false,
        };
        let forest_mesh = build_particle_mesh_with_context(
            [0.0, 68.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            2.0,
            &weather,
            &wind,
            &settings,
            Some(&forest),
        );
        assert!(forest_mesh.particle_count > 0);
        assert!(forest_mesh.emissive_flags.contains(&1));
        assert!(forest_mesh.emissive_flags.contains(&0));
    }
}
