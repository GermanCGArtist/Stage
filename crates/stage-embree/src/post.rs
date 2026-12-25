//! What happens to the traced picture: accumulation, bloom and the conversion to half floats. The
//! results match `stage-nvidia/native/path_tracer_post.cu`.

use half::f16;
use rayon::prelude::*;

pub type Pixel = [f32; 4];

fn luminance(c: &Pixel) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn sane(v: f32) -> f32 {
    if v.is_finite() { v.max(0.0) } else { 0.0 }
}

/// Averages all samples since the view last changed.
#[derive(Default)]
pub struct Accumulation {
    pub pixels: Vec<Pixel>,
    /// Mean luminance, sum of squared differences and count, for adaptive sampling.
    pub variance: Vec<Pixel>,
    pub samples: u32,
}

impl Accumulation {
    pub fn add(&mut self, traced: &[Pixel], added: u32) {
        if self.pixels.len() != traced.len() {
            self.pixels = vec![[0.0; 4]; traced.len()];
            self.variance = vec![[0.0; 4]; traced.len()];
            self.samples = 0;
        }
        let first = self.samples == 0;
        self.samples += added;
        let weight = added as f32 / self.samples as f32;
        (self.pixels.par_iter_mut())
            .zip(&mut self.variance)
            .zip(traced)
            .for_each(|((sum, var), new)| {
                if !first && new[3] < 0.5 {
                    return; // skipped by adaptive sampling
                }
                let new = [sane(new[0]), sane(new[1]), sane(new[2]), 1.0];
                let lum = luminance(&new);
                if first {
                    *sum = new;
                    *var = [lum, 0.0, 1.0, 0.0];
                    return;
                }
                for (old, new) in sum.iter_mut().zip(new).take(3) {
                    *old = *old * (1.0 - weight) + new * weight;
                }
                let count = var[2] + 1.0;
                let delta = lum - var[0];
                let mean = var[0] + delta / count;
                *var = [mean, (var[1] + delta * (lum - mean)).max(0.0), count, 0.0];
            });
    }
}

const BLUR: [f32; 7] = [
    0.13298, 0.12585, 0.10670, 0.08102, 0.05512, 0.03358, 0.01832,
];

struct Bloom {
    pixels: Vec<Pixel>,
    width: usize,
    height: usize,
}

impl Bloom {
    fn new(src: &[Pixel], width: usize, height: usize, threshold: f32) -> Self {
        let (w, h) = ((width / 2).max(1), (height / 2).max(1));
        let mut bright = vec![[0.0; 4]; w * h];
        bright.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for (x, out) in row.iter_mut().enumerate() {
                let (x0, y0) = ((x * 2).min(width - 1), (y * 2).min(height - 1));
                let (x1, y1) = ((x0 + 1).min(width - 1), (y0 + 1).min(height - 1));
                let four =
                    [(x0, y0), (x1, y0), (x0, y1), (x1, y1)].map(|(x, y)| src[y * width + x]);
                let mean: Pixel =
                    std::array::from_fn(|i| sane(four.iter().map(|c| c[i]).sum::<f32>() * 0.25));
                let lum = luminance(&mean);
                let soft = 0.5 * threshold.max(0.01);
                let knee = (lum - threshold + soft).clamp(0.0, 2.0 * soft);
                let part = (lum - threshold).max(knee * knee / (4.0 * soft + 1e-5));
                let scale = if lum > 1e-5 {
                    (part / lum).min(16.0)
                } else {
                    0.0
                };
                *out = mean.map(|v| v * scale);
            }
        });
        let across = blur(&bright, w, h, 2, 0);
        Self {
            pixels: blur(&across, w, h, 0, 2),
            width: w,
            height: h,
        }
    }

    fn sample(&self, u: f32, v: f32) -> Pixel {
        let fx = (u * self.width as f32 - 0.5).clamp(0.0, (self.width - 1) as f32);
        let fy = (v * self.height as f32 - 0.5).clamp(0.0, (self.height - 1) as f32);
        let (x0, y0) = (fx as usize, fy as usize);
        let (x1, y1) = ((x0 + 1).min(self.width - 1), (y0 + 1).min(self.height - 1));
        let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
        let at = |x: usize, y: usize, i: usize| self.pixels[y * self.width + x][i];
        std::array::from_fn(|i| {
            let top = at(x0, y0, i) * (1.0 - tx) + at(x1, y0, i) * tx;
            let bottom = at(x0, y1, i) * (1.0 - tx) + at(x1, y1, i) * tx;
            top * (1.0 - ty) + bottom * ty
        })
    }
}

fn blur(src: &[Pixel], w: usize, h: usize, dx: isize, dy: isize) -> Vec<Pixel> {
    let mut out = vec![[0.0; 4]; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, out) in row.iter_mut().enumerate() {
            for (k, weight) in (-6isize..=6).map(|k| (k, BLUR[k.unsigned_abs()])) {
                let sx = (x as isize + dx * k).clamp(0, w as isize - 1) as usize;
                let sy = (y as isize + dy * k).clamp(0, h as isize - 1) as usize;
                let c = &src[sy * w + sx];
                for i in 0..3 {
                    out[i] += c[i] * weight;
                }
            }
        }
    });
    out
}

/// Adds bloom and writes RGBA half floats.
pub fn finish(src: &[Pixel], width: usize, threshold: f32, intensity: f32, out: &mut [u16]) {
    let height = src.len() / width;
    let bloom = (intensity > 1e-4).then(|| Bloom::new(src, width, height, threshold));
    out.par_chunks_mut(width * 4)
        .zip(src.par_chunks(width))
        .enumerate()
        .for_each(|(y, (out, src))| {
            for (x, (out, c)) in out.as_chunks_mut::<4>().0.iter_mut().zip(src).enumerate() {
                let glow = bloom.as_ref().map_or([0.0; 4], |bloom| {
                    bloom.sample(
                        (x as f32 + 0.5) / width as f32,
                        (y as f32 + 0.5) / height as f32,
                    )
                });
                let part = |i: usize| {
                    f16::from_f32((sane(c[i]) + glow[i] * intensity).min(65000.0)).to_bits()
                };
                *out = [part(0), part(1), part(2), f16::ONE.to_bits()];
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accumulation_weighs_samples_and_keeps_skipped_pixels() {
        let mut sum = Accumulation::default();
        sum.add(&[[1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 1.0]], 1);
        sum.add(&[[4.0, 4.0, f32::NAN, 1.0], [0.0; 4]], 2);
        assert_eq!(sum.samples, 3);
        for (got, want) in sum.pixels[0].iter().zip([3.0, 3.0, 1.0 / 3.0]) {
            assert!((got - want).abs() < 1e-6, "{:?}", sum.pixels[0]);
        }
        assert_eq!(sum.pixels[1], [2.0, 2.0, 2.0, 1.0]);
        assert_eq!(sum.variance[1][2], 1.0);
        // Another size starts over.
        sum.add(&[[5.0, 5.0, 5.0, 1.0]], 1);
        assert_eq!((sum.samples, sum.pixels[0][0]), (1, 5.0));
    }

    #[test]
    fn bloom_only_spreads_bright_light() {
        let (w, h) = (32, 32);
        let mut picture = vec![[0.1, 0.1, 0.1, 1.0]; w * h];
        let mut out = vec![0; w * h * 4];
        finish(&picture, w, 1.0, 0.5, &mut out);
        let dim = |i: usize| f16::from_bits(out[i * 4]).to_f32();
        assert!((dim(0) - 0.1).abs() < 1e-3);
        picture[16 * w + 16] = [50.0, 50.0, 50.0, 1.0];
        finish(&picture, w, 1.0, 0.5, &mut out);
        let near = f16::from_bits(out[(16 * w + 20) * 4]).to_f32();
        assert!(near > 0.12, "{near}");
    }
}
