//! Color tables in the `.cube` format that most grading programs write.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// The color table of a look. It changes the finished picture, not HDR output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LutSettings {
    pub file: Option<PathBuf>,
    /// 0 leaves the picture alone, 1 applies the table fully.
    pub strength: f32,
}

impl Default for LutSettings {
    fn default() -> Self {
        Self {
            file: None,
            strength: 1.0,
        }
    }
}

/// Colors for every combination of `size` steps of red, green and blue. Red changes fastest.
#[derive(Debug, Clone, PartialEq)]
pub struct Lut {
    size: usize,
    colors: Vec<[f32; 3]>,
}

const LARGEST: usize = 129;
/// Steps of the table that replaces three separate curves.
const FROM_CURVES: usize = 64;

impl Lut {
    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path)
            .map_err(|error| format!("Cannot read {}: {error}", path.display()))?;
        Self::parse(&String::from_utf8_lossy(&bytes))
            .map_err(|error| format!("{} is not a usable .cube file: {error}", path.display()))
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        let mut size = None;
        let (mut low, mut high) = ([0.0f32; 3], [1.0f32; 3]);
        let mut colors: Vec<[f32; 3]> = Vec::new();
        for (number, line) in text.lines().enumerate() {
            let line = line.trim_start_matches('\u{feff}').trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let wrong = || format!("line {} makes no sense", number + 1);
            let mut words = line.split_whitespace();
            let first = words.next().unwrap_or_default();
            let mut triple = |first: Option<&str>| -> Option<[f32; 3]> {
                let mut next = || -> Option<f32> {
                    let value: f32 = words.next()?.parse().ok()?;
                    value.is_finite().then_some(value)
                };
                let red = match first {
                    Some(word) => word.parse().ok().filter(|v: &f32| v.is_finite())?,
                    None => next()?,
                };
                Some([red, next()?, next()?])
            };
            match first {
                "TITLE" => {}
                "DOMAIN_MIN" => low = triple(None).ok_or_else(wrong)?,
                "DOMAIN_MAX" => high = triple(None).ok_or_else(wrong)?,
                "LUT_1D_INPUT_RANGE" | "LUT_3D_INPUT_RANGE" => {
                    let mut next = || words.next()?.parse::<f32>().ok();
                    let (from, to) = next().zip(next()).ok_or_else(wrong)?;
                    (low, high) = ([from; 3], [to; 3]);
                }
                "LUT_1D_SIZE" | "LUT_3D_SIZE" => {
                    let steps: usize = words
                        .next()
                        .and_then(|word| word.parse().ok())
                        .ok_or_else(wrong)?;
                    size = Some((first == "LUT_3D_SIZE", steps));
                }
                // Other programs' own keywords.
                word if word.starts_with(|letter: char| letter.is_ascii_alphabetic()) => {}
                word => colors.push(triple(Some(word)).ok_or_else(wrong)?),
            }
        }
        let (cube, size) = size.ok_or("it does not name its size")?;
        let largest = if cube { LARGEST } else { 65_536 };
        if !(2..=largest).contains(&size) {
            return Err(format!("the size {size} is not supported"));
        }
        let expected = if cube { size.pow(3) } else { size };
        if colors.len() != expected {
            return Err(format!(
                "it holds {} colors instead of {expected}",
                colors.len()
            ));
        }
        if (0..3).any(|channel| high[channel] <= low[channel]) {
            return Err("its input range is empty".into());
        }
        let table = Self { size, colors };
        if cube && low == [0.0; 3] && high == [1.0; 3] {
            return Ok(table);
        }
        // Later steps only know cubes from 0 to 1.
        let steps = if cube { size } else { FROM_CURVES };
        Ok(Self::build(steps, |color| {
            let place: [f32; 3] = std::array::from_fn(|channel| {
                (color[channel] - low[channel]) / (high[channel] - low[channel])
            });
            if cube {
                table.look_up(place)
            } else {
                std::array::from_fn(|channel| table.curve(place[channel])[channel])
            }
        }))
    }

    fn build(size: usize, color: impl Fn([f32; 3]) -> [f32; 3]) -> Self {
        let step = |index: usize| index as f32 / (size - 1) as f32;
        let colors = (0..size.pow(3))
            .map(|index| {
                color([
                    step(index % size),
                    step(index / size % size),
                    step(index / size / size),
                ])
            })
            .collect();
        Self { size, colors }
    }

    fn curve(&self, value: f32) -> [f32; 3] {
        let place = value.clamp(0.0, 1.0) * (self.size - 1) as f32;
        let index = (place as usize).min(self.size - 2);
        let part = place - index as f32;
        let (a, b) = (self.colors[index], self.colors[index + 1]);
        std::array::from_fn(|channel| a[channel] + (b[channel] - a[channel]) * part)
    }

    pub fn look_up(&self, color: [f32; 3]) -> [f32; 3] {
        let place = color.map(|value| value.clamp(0.0, 1.0) * (self.size - 1) as f32);
        let low = place.map(|value| (value as usize).min(self.size - 2));
        let mut sum = [0.0; 3];
        for corner in 0..8usize {
            let mut weight = 1.0;
            let mut index = 0;
            for channel in (0..3).rev() {
                let up = corner >> channel & 1;
                let part = place[channel] - low[channel] as f32;
                weight *= if up == 1 { part } else { 1.0 - part };
                index = index * self.size + low[channel] + up;
            }
            for (total, value) in sum.iter_mut().zip(self.colors[index]) {
                *total += value * weight;
            }
        }
        sum
    }

    /// The table mixed with the unchanged colors.
    pub fn with_strength(&self, strength: f32) -> Self {
        let strength = strength.clamp(0.0, 1.0);
        let plain = Self::build(self.size, |color| color);
        let colors = (self.colors.iter().zip(&plain.colors))
            .map(|(new, old)| std::array::from_fn(|c| old[c] + (new[c] - old[c]) * strength))
            .collect();
        Self { colors, ..*self }
    }

    pub fn size(&self) -> usize {
        self.size
    }

    /// Half floats with an unused fourth channel, as graphics cards want them.
    pub fn texels(&self) -> Vec<[u16; 4]> {
        self.colors
            .iter()
            .map(|[r, g, b]| [*r, *g, *b, 1.0].map(f32_to_half))
            .collect()
    }
}

/// The nearest IEEE 754 half float.
pub fn f32_to_half(value: f32) -> u16 {
    let sign = if value.is_sign_negative() { 0x8000 } else { 0 };
    let size = value.abs();
    if size.is_nan() {
        return 0x7e00;
    }
    if size >= 65_520.0 {
        return sign | 0x7c00;
    }
    if size < 2.0f32.powi(-14) {
        return sign | (size * 2.0f32.powi(24)).round_ties_even() as u16;
    }
    let bits = size.to_bits();
    let (exponent, fraction) = ((bits >> 23) as i32 - 127 + 15, bits & 0x7f_ffff);
    let rounded = f32::from_bits(0x3f80_0000 | fraction) * 1024.0;
    let rounded = rounded.round_ties_even() as u32 - 1024;
    // A fraction that rounds up to 1024 carries into the exponent.
    sign | ((exponent as u32) << 10).wrapping_add(rounded) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: [f32; 3], b: [f32; 3]) -> bool {
        a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-4)
    }

    #[test]
    fn red_changes_fastest() {
        // Swaps red and blue.
        let mut text = String::from("# made up\nTITLE \"swap\"\nLUT_3D_SIZE 2\n\n");
        for blue in 0..2 {
            for green in 0..2 {
                for red in 0..2 {
                    text += &format!("{blue} {green} {red}\r\n");
                }
            }
        }
        let lut = Lut::parse(&text).unwrap();
        assert!(close(lut.look_up([0.8, 0.3, 0.1]), [0.1, 0.3, 0.8]));
        let half = lut.with_strength(0.5);
        assert!(close(half.look_up([0.8, 0.3, 0.1]), [0.45, 0.3, 0.45]));
        assert!(close(
            lut.with_strength(0.0).look_up([0.8, 0.3, 0.1]),
            [0.8, 0.3, 0.1]
        ));
    }

    #[test]
    fn curves_and_other_ranges_become_a_cube() {
        let curve = "LUT_1D_SIZE 2\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 2 2 2\n1 0 0\n0 1 0.5\n";
        let lut = Lut::parse(curve).unwrap();
        assert!(close(lut.look_up([1.0, 1.0, 1.0]), [0.5, 0.5, 0.25]));
        assert!(close(lut.look_up([0.0, 0.5, 0.0]), [1.0, 0.25, 0.0]));
    }

    #[test]
    fn damaged_files_are_refused() {
        for text in [
            "",
            "0 0 0\n",
            "LUT_3D_SIZE 2\n0 0 0\n",
            "LUT_3D_SIZE 9000\n",
            "LUT_1D_SIZE 2\n0 0 0\n1 1 x\n",
            "LUT_1D_SIZE 2\nDOMAIN_MAX 0 0 0\n0 0 0\n1 1 1\n",
        ] {
            assert!(Lut::parse(text).is_err(), "{text}");
        }
    }

    #[test]
    fn halves_are_exact() {
        for (value, bits) in [
            (0.0, 0),
            (1.0, 0x3c00),
            (-2.0, 0xc000),
            (0.333_251_95, 0x3555),
            (65_504.0, 0x7bff),
            (1e9, 0x7c00),
            (5.960_464_5e-8, 1),
            (0.999_99, 0x3c00),
        ] {
            assert_eq!(f32_to_half(value), bits, "{value}");
        }
    }
}
