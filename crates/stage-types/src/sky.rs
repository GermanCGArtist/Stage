//! What the sky shows besides the time of day and the clouds.

use serde::{Deserialize, Serialize};

use crate::{ClockSource, LookSettings};

/// Everything defaults to a plain sky with stars and a full moon. The rest is added on demand.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SkySettings {
    pub stars: f32,
    pub star_density: f32,
    pub star_size: f32,
    pub twinkle: f32,
    pub milky_way: f32,
    pub planets: f32,
    /// Shooting stars per minute.
    pub meteors: f32,
    /// Faint green glow above the horizon at night.
    pub airglow: f32,
    /// Turns the stars in addition to the rotation that follows the time of day.
    pub star_rotation_deg: f32,
    /// How much of the night sky stays visible by day.
    pub night_by_day: f32,

    pub moon: f32,
    pub moon_size: f32,
    /// 0 is a new moon, 0.5 a full moon.
    pub moon_phase: f32,
    pub moon_color: [f32; 3],
    /// Light that the moon casts on the world.
    pub moonlight: f32,
    /// Places the moon by hand instead of opposite the sun.
    pub custom_moon: bool,
    pub moon_elevation_deg: f32,
    pub moon_azimuth_deg: f32,

    pub aurora: f32,
    pub aurora_coverage: f32,
    pub aurora_height: f32,
    pub aurora_speed: f32,
    /// How clearly single rays stand out in the curtains.
    pub aurora_rays: f32,
    pub aurora_direction_deg: f32,
    pub aurora_low_color: [f32; 3],
    pub aurora_high_color: [f32; 3],

    pub sun_size: f32,
    /// Ring and side suns of ice crystals.
    pub halo: f32,
    /// 1 covers the sun completely.
    pub eclipse: f32,
    pub rainbow: f32,
    /// Lightning strikes per minute.
    pub lightning: f32,

    pub cirrus: f32,
    /// World height of the cloud base.
    pub cloud_height: f32,
    pub cloud_thickness: f32,
    pub cloud_speed: f32,
    pub cloud_shadows: f32,
}

impl Default for SkySettings {
    fn default() -> Self {
        Self {
            stars: 1.0,
            star_density: 0.5,
            star_size: 1.0,
            twinkle: 0.4,
            milky_way: 0.35,
            planets: 0.5,
            meteors: 0.0,
            airglow: 0.2,
            star_rotation_deg: 0.0,
            night_by_day: 0.0,
            moon: 1.0,
            moon_size: 1.0,
            moon_phase: 0.5,
            moon_color: [0.78, 0.87, 1.0],
            moonlight: 1.0,
            custom_moon: false,
            moon_elevation_deg: 40.0,
            moon_azimuth_deg: 160.0,
            aurora: 0.0,
            aurora_coverage: 0.6,
            aurora_height: 1.0,
            aurora_speed: 1.0,
            aurora_rays: 0.6,
            aurora_direction_deg: 0.0,
            aurora_low_color: [0.10, 1.0, 0.42],
            aurora_high_color: [0.52, 0.16, 0.95],
            sun_size: 1.0,
            halo: 0.0,
            eclipse: 0.0,
            rainbow: 0.0,
            lightning: 0.0,
            cirrus: 0.0,
            cloud_height: 260.0,
            cloud_thickness: 90.0,
            cloud_speed: 1.0,
            cloud_shadows: 0.7,
        }
    }
}

/// Starting points for skies that need several settings at once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkyPreset {
    Plain,
    StarryNight,
    Aurora,
    BloodMoon,
    MeteorShower,
    Eclipse,
    Rainbow,
    Thunderstorm,
}

impl SkyPreset {
    pub const ALL: [(Self, &'static str); 8] = [
        (Self::Plain, "Plain"),
        (Self::StarryNight, "Milky Way"),
        (Self::Aurora, "Aurora"),
        (Self::BloodMoon, "Blood moon"),
        (Self::MeteorShower, "Meteors"),
        (Self::Eclipse, "Eclipse"),
        (Self::Rainbow, "Rainbow"),
        (Self::Thunderstorm, "Thunderstorm"),
    ];

    /// The time of day at which this sky can be seen, if it matters.
    pub const fn time_of_day(self) -> Option<f32> {
        match self {
            Self::StarryNight | Self::Aurora | Self::BloodMoon | Self::MeteorShower => Some(23.0),
            Self::Eclipse => Some(11.0),
            Self::Rainbow => Some(16.6),
            Self::Plain | Self::Thunderstorm => None,
        }
    }

    pub fn settings(self) -> SkySettings {
        let plain = SkySettings::default();
        match self {
            Self::Plain => plain,
            Self::StarryNight => SkySettings {
                stars: 1.4,
                star_density: 0.8,
                milky_way: 1.2,
                planets: 1.0,
                airglow: 0.5,
                moon_phase: 0.04,
                ..plain
            },
            Self::Aurora => SkySettings {
                aurora: 1.0,
                moon_phase: 0.12,
                ..plain
            },
            Self::BloodMoon => SkySettings {
                moon: 1.1,
                moon_size: 2.2,
                moon_color: [0.80, 0.13, 0.05],
                milky_way: 0.6,
                ..plain
            },
            Self::MeteorShower => SkySettings {
                meteors: 40.0,
                milky_way: 0.7,
                moon_phase: 0.04,
                ..plain
            },
            Self::Eclipse => SkySettings {
                eclipse: 1.0,
                sun_size: 1.6,
                ..plain
            },
            Self::Rainbow => SkySettings {
                rainbow: 1.0,
                ..plain
            },
            Self::Thunderstorm => SkySettings {
                lightning: 14.0,
                cloud_height: 210.0,
                cloud_thickness: 150.0,
                cloud_speed: 2.5,
                ..plain
            },
        }
    }
}

impl LookSettings {
    /// Shows a sky, with the time of day and the weather that it needs.
    pub fn apply_sky_preset(&mut self, preset: SkyPreset) {
        self.sky = preset.settings();
        if let Some(hours) = preset.time_of_day() {
            self.time_of_day = hours;
            self.custom_sun = false;
            self.weather_rain = 0.0;
            self.clock = Some(ClockSource::Manual);
        }
        match preset {
            SkyPreset::Plain => {}
            SkyPreset::Rainbow => self.cloud_coverage = self.cloud_coverage.clamp(0.2, 0.45),
            SkyPreset::Thunderstorm => {
                self.weather_rain = 0.6;
                self.cloud_coverage = self.cloud_coverage.max(0.8);
                self.cloud_density = self.cloud_density.max(0.7);
                self.clock = Some(ClockSource::Manual);
            }
            _ => self.cloud_coverage = self.cloud_coverage.min(0.15),
        }
    }
}

impl SkySettings {
    /// The sky between `self` and `next`. Angles take the shorter way round.
    pub fn blend(&self, next: &Self, t: f32) -> Self {
        let mix = |a: f32, b: f32| a + (b - a) * t;
        let color = |a: [f32; 3], b: [f32; 3]| std::array::from_fn(|i| mix(a[i], b[i]));
        let turn = |a: f32, b: f32, full: f32| {
            let way = (b - a + full * 0.5).rem_euclid(full) - full * 0.5;
            (a + way * t).rem_euclid(full)
        };
        Self {
            stars: mix(self.stars, next.stars),
            star_density: mix(self.star_density, next.star_density),
            star_size: mix(self.star_size, next.star_size),
            twinkle: mix(self.twinkle, next.twinkle),
            milky_way: mix(self.milky_way, next.milky_way),
            planets: mix(self.planets, next.planets),
            meteors: mix(self.meteors, next.meteors),
            airglow: mix(self.airglow, next.airglow),
            star_rotation_deg: mix(self.star_rotation_deg, next.star_rotation_deg),
            night_by_day: mix(self.night_by_day, next.night_by_day),
            moon: mix(self.moon, next.moon),
            moon_size: mix(self.moon_size, next.moon_size),
            moon_phase: turn(self.moon_phase, next.moon_phase, 1.0),
            moon_color: color(self.moon_color, next.moon_color),
            moonlight: mix(self.moonlight, next.moonlight),
            custom_moon: if t < 0.5 {
                self.custom_moon
            } else {
                next.custom_moon
            },
            moon_elevation_deg: mix(self.moon_elevation_deg, next.moon_elevation_deg),
            moon_azimuth_deg: turn(self.moon_azimuth_deg, next.moon_azimuth_deg, 360.0),
            aurora: mix(self.aurora, next.aurora),
            aurora_coverage: mix(self.aurora_coverage, next.aurora_coverage),
            aurora_height: mix(self.aurora_height, next.aurora_height),
            aurora_speed: mix(self.aurora_speed, next.aurora_speed),
            aurora_rays: mix(self.aurora_rays, next.aurora_rays),
            aurora_direction_deg: turn(self.aurora_direction_deg, next.aurora_direction_deg, 360.0),
            aurora_low_color: color(self.aurora_low_color, next.aurora_low_color),
            aurora_high_color: color(self.aurora_high_color, next.aurora_high_color),
            sun_size: mix(self.sun_size, next.sun_size),
            halo: mix(self.halo, next.halo),
            eclipse: mix(self.eclipse, next.eclipse),
            rainbow: mix(self.rainbow, next.rainbow),
            lightning: mix(self.lightning, next.lightning),
            cirrus: mix(self.cirrus, next.cirrus),
            cloud_height: mix(self.cloud_height, next.cloud_height),
            cloud_thickness: mix(self.cloud_thickness, next.cloud_thickness),
            cloud_speed: mix(self.cloud_speed, next.cloud_speed),
            cloud_shadows: mix(self.cloud_shadows, next.cloud_shadows),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CueLook;

    #[test]
    fn older_projects_get_the_plain_sky() {
        assert_eq!(
            serde_json::from_str::<SkySettings>("{}").unwrap(),
            SkySettings::default()
        );
    }

    #[test]
    fn an_aurora_fades_in_between_cues_that_hold_a_look() {
        let mut project = crate::StageProject::demo_citadel();
        project.look.clock = Some(ClockSource::Timeline);
        let before = project.effective_look_at(10.0, None);
        assert_eq!(
            before.sky, project.look.sky,
            "older cues leave the look alone"
        );

        let mut look = project.look.clone();
        project.look_keyframes[0].look = Some(CueLook::of(&look));
        look.apply_sky_preset(SkyPreset::Aurora);
        project.look_keyframes[2].look = Some(CueLook::of(&look));
        let aurora = |time| project.effective_look_at(time, None).sky.aurora;
        assert_eq!(aurora(0.0), 0.0);
        assert!((aurora(30.0) - 0.5).abs() < 1e-3);
        assert_eq!(aurora(75.0), 1.0);
        project.look.clock = Some(ClockSource::Manual);
        assert_eq!(project.effective_look_at(75.0, None).sky.aurora, 0.0);
    }

    #[test]
    fn blending_reaches_both_ends_and_turns_the_short_way() {
        let mut a = SkyPreset::Aurora.settings();
        let mut b = SkyPreset::BloodMoon.settings();
        (a.aurora_direction_deg, b.aurora_direction_deg) = (350.0, 10.0);
        assert_eq!(a.blend(&b, 0.0).aurora, a.aurora);
        assert!((a.blend(&b, 1.0).moon_color[2] - b.moon_color[2]).abs() < 1e-6);
        let middle = a.blend(&b, 0.5);
        assert_eq!(middle.aurora, 0.5);
        assert!(
            middle
                .aurora_direction_deg
                .min(360.0 - middle.aurora_direction_deg)
                < 0.01
        );
    }
}
