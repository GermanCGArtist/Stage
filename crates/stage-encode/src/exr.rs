//! Writes OpenEXR images: one part, scan lines, ZIP compression.

use std::io::{self, Write};

use flate2::Compression;
use flate2::write::ZlibEncoder;

/// Scan lines that are compressed together, as the format prescribes for ZIP.
const BLOCK_LINES: usize = 16;

/// The values of a channel, row by row from the top.
pub enum Samples<'a> {
    /// IEEE 754 half floats as bits. Takes every `step`th value, starting at `first`.
    Half {
        bits: &'a [u16],
        first: usize,
        step: usize,
    },
    Float(&'a [f32]),
}

pub struct Channel<'a> {
    pub name: &'a str,
    pub samples: Samples<'a>,
}

fn attribute(out: &mut Vec<u8>, name: &str, kind: &str, value: &[u8]) {
    for text in [name, kind] {
        out.extend_from_slice(text.as_bytes());
        out.push(0);
    }
    out.extend_from_slice(&(value.len() as i32).to_le_bytes());
    out.extend_from_slice(value);
}

fn header(width: usize, height: usize, channels: &[Channel]) -> Vec<u8> {
    let mut out = Vec::with_capacity(512);
    out.extend_from_slice(&20_000_630_u32.to_le_bytes());
    out.extend_from_slice(&2_u32.to_le_bytes());

    let mut list = Vec::new();
    for channel in channels {
        list.extend_from_slice(channel.name.as_bytes());
        list.push(0);
        let kind = match channel.samples {
            Samples::Half { .. } => 1_i32,
            Samples::Float(_) => 2,
        };
        for value in [kind, 0, 1, 1] {
            list.extend_from_slice(&value.to_le_bytes());
        }
    }
    list.push(0);
    let window: Vec<u8> = [0, 0, width as i32 - 1, height as i32 - 1]
        .iter()
        .flat_map(|side| side.to_le_bytes())
        .collect();
    let one = 1.0_f32.to_le_bytes();
    attribute(&mut out, "channels", "chlist", &list);
    // 3 is ZIP with blocks of 16 lines.
    attribute(&mut out, "compression", "compression", &[3]);
    attribute(&mut out, "dataWindow", "box2i", &window);
    attribute(&mut out, "displayWindow", "box2i", &window);
    attribute(&mut out, "lineOrder", "lineOrder", &[0]);
    attribute(&mut out, "pixelAspectRatio", "float", &one);
    attribute(&mut out, "screenWindowCenter", "v2f", &[0; 8]);
    attribute(&mut out, "screenWindowWidth", "float", &one);
    out.push(0);
    out
}

/// Reorders bytes the way the format wants them before zlib, which makes them compress well.
fn prepare(raw: &[u8], out: &mut Vec<u8>) {
    out.clear();
    out.extend(raw.iter().step_by(2));
    out.extend(raw.iter().skip(1).step_by(2));
    let mut previous = out.first().copied().unwrap_or(0);
    for byte in out.iter_mut().skip(1) {
        let value = *byte;
        *byte = value.wrapping_sub(previous).wrapping_add(128);
        previous = value;
    }
}

/// Writes one image. Channels are sorted by name, as readers expect.
pub fn write_exr(
    out: &mut impl Write,
    width: u32,
    height: u32,
    mut channels: Vec<Channel>,
) -> io::Result<()> {
    let (width, height) = (width as usize, height as usize);
    let pixels = width * height;
    for channel in &channels {
        let enough = match channel.samples {
            Samples::Half { bits, first, step } => {
                step > 0 && bits.len() > first + (pixels.max(1) - 1) * step
            }
            Samples::Float(values) => values.len() >= pixels,
        };
        if pixels == 0 || !enough {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("channel {} does not fill the image", channel.name),
            ));
        }
    }
    channels.sort_by(|a, b| a.name.cmp(b.name));

    let mut blocks = Vec::with_capacity(height.div_ceil(BLOCK_LINES));
    let (mut raw, mut prepared) = (Vec::new(), Vec::new());
    for top in (0..height).step_by(BLOCK_LINES) {
        raw.clear();
        for y in top..(top + BLOCK_LINES).min(height) {
            let row = y * width..(y + 1) * width;
            for channel in &channels {
                match channel.samples {
                    Samples::Half { bits, first, step } => {
                        for pixel in row.clone() {
                            raw.extend_from_slice(&bits[first + pixel * step].to_le_bytes());
                        }
                    }
                    Samples::Float(values) => {
                        for value in &values[row.clone()] {
                            raw.extend_from_slice(&value.to_le_bytes());
                        }
                    }
                }
            }
        }
        prepare(&raw, &mut prepared);
        let mut encoder = ZlibEncoder::new(Vec::with_capacity(raw.len() / 2), Compression::fast());
        encoder.write_all(&prepared)?;
        let packed = encoder.finish()?;
        // Readers take a block of full size as uncompressed.
        blocks.push(if packed.len() < raw.len() {
            packed
        } else {
            raw.clone()
        });
    }

    let header = header(width, height, &channels);
    let mut offset = (header.len() + blocks.len() * 8) as u64;
    out.write_all(&header)?;
    for block in &blocks {
        out.write_all(&offset.to_le_bytes())?;
        offset += block.len() as u64 + 8;
    }
    for (index, block) in blocks.iter().enumerate() {
        out.write_all(&((index * BLOCK_LINES) as i32).to_le_bytes())?;
        out.write_all(&(block.len() as i32).to_le_bytes())?;
        out.write_all(block)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Read;

    use super::*;

    /// Reads one block back, as the format describes it.
    fn unpack(block: &[u8], full: usize) -> Vec<u8> {
        if block.len() == full {
            return block.to_vec();
        }
        let mut bytes = Vec::new();
        flate2::read::ZlibDecoder::new(block)
            .read_to_end(&mut bytes)
            .unwrap();
        for index in 1..bytes.len() {
            bytes[index] = bytes[index]
                .wrapping_add(bytes[index - 1])
                .wrapping_sub(128);
        }
        let (even, odd) = bytes.split_at(bytes.len().div_ceil(2));
        (0..bytes.len())
            .map(|index| if index % 2 == 0 { even } else { odd }[index / 2])
            .collect()
    }

    #[test]
    fn channels_are_sorted_and_come_back_exactly() {
        let (width, height) = (5_usize, 19_usize);
        let depth: Vec<f32> = (0..width * height).map(|i| i as f32 * 0.37).collect();
        let color: Vec<u16> = (0..width * height * 4).map(|i| i as u16 * 7).collect();
        let channel = |name, first| Channel {
            name,
            samples: Samples::Half {
                bits: &color,
                first,
                step: 4,
            },
        };
        let z = Channel {
            name: "Z",
            samples: Samples::Float(&depth),
        };
        let mut file = Vec::new();
        let channels = vec![z, channel("R", 0), channel("B", 2)];
        write_exr(&mut file, width as u32, height as u32, channels).unwrap();

        // Two offsets follow the header: 16 lines and the 3 that are left.
        let header = header(
            width,
            height,
            &[
                channel("B", 2),
                channel("R", 0),
                Channel {
                    name: "Z",
                    samples: Samples::Float(&depth),
                },
            ],
        );
        assert!(file.starts_with(&header));
        let int = |at: usize| i32::from_le_bytes(file[at..at + 4].try_into().unwrap()) as usize;
        for (block, lines) in [(0, 16), (1, 3)] {
            let start = int(header.len() + block * 8);
            assert_eq!(int(start), block * 16);
            let size = int(start + 4);
            let row = width * 8;
            let raw = unpack(&file[start + 8..start + 8 + size], lines * row);
            for line in 0..lines {
                let y = block * 16 + line;
                for x in 0..width {
                    let pixel = y * width + x;
                    let half = |at: usize| u16::from_le_bytes([raw[at], raw[at + 1]]);
                    assert_eq!(half(line * row + x * 2), color[pixel * 4 + 2]);
                    assert_eq!(half(line * row + (width + x) * 2), color[pixel * 4]);
                    let at = line * row + width * 4 + x * 4;
                    let value = f32::from_le_bytes(raw[at..at + 4].try_into().unwrap());
                    assert_eq!(value, depth[pixel]);
                }
            }
        }
        let short = vec![Channel {
            name: "Z",
            samples: Samples::Float(&depth[1..]),
        }];
        assert!(write_exr(&mut Vec::new(), width as u32, height as u32, short).is_err());
    }
}
