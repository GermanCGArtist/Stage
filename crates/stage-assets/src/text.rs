//! Draws text into a picture, with the letters of the game or of a font file.

use std::path::PathBuf;
use std::sync::Arc;

use ab_glyph::{Font, FontRef, FontVec, PxScale, ScaleFont};
use hashbrown::HashMap;
use serde::Deserialize;
use stage_types::{OverlayPicture, TitleFont};

use crate::atlas::decode_first_frame_rgba;
use crate::packs::{AssetPackStack, texture_id_to_asset_path};

/// A line of the game's font is nine of its pixels high.
const PIXEL_LINE: f32 = 9.0;

/// One or more lines of centred text. Lengths are in pixels.
#[derive(Debug, Clone, PartialEq)]
pub struct TextBlock {
    pub text: String,
    pub center: [f32; 2],
    pub line_height: f32,
    pub color: [u8; 3],
    pub opacity: f32,
    pub font: TitleFont,
    pub font_file: Option<PathBuf>,
    pub shadow: bool,
    /// A dark see-through box behind the text, as behind the names of players.
    pub plate: bool,
}

struct PixelGlyph {
    /// Width and height in pixels of the font's picture.
    size: [usize; 2],
    coverage: Vec<u8>,
    /// How large one of those pixels is, compared to those of the usual font.
    scale: f32,
    ascent: f32,
    advance: f32,
}

#[derive(Deserialize)]
struct FontJson {
    providers: Vec<Provider>,
}

#[derive(Deserialize)]
struct Provider {
    #[serde(rename = "type")]
    kind: String,
    file: Option<String>,
    #[serde(default = "usual_height")]
    height: f32,
    #[serde(default)]
    ascent: f32,
    #[serde(default)]
    chars: Vec<String>,
}

fn usual_height() -> f32 {
    8.0
}

pub struct TextPainter {
    game: HashMap<char, PixelGlyph>,
    plain: FontRef<'static>,
    files: HashMap<PathBuf, Option<FontVec>>,
    last: Option<Drawn>,
}

struct Drawn {
    size: (u32, u32),
    blocks: Vec<TextBlock>,
    picture: Option<Arc<OverlayPicture>>,
}

enum Glyph<'a> {
    Pixels(&'a PixelGlyph),
    Outline(&'a dyn OutlineFont, char),
}

/// A letter and how far from the start of its line it is.
struct Placed<'a> {
    glyph: Glyph<'a>,
    x: f32,
}

struct Line<'a> {
    letters: Vec<Placed<'a>>,
    width: f32,
}

/// Coverage of an area, from 0 to 1.
struct Mask {
    x: i32,
    y: i32,
    width: usize,
    height: usize,
    values: Vec<f32>,
}

impl Mask {
    /// Covers the given area as far as it lies within the picture.
    fn over([left, top, right, bottom]: [f32; 4], size: (u32, u32)) -> Option<Self> {
        let x = (left.floor() as i32).max(0);
        let y = (top.floor() as i32).max(0);
        let width = usize::try_from((right.ceil() as i32).min(size.0 as i32) - x).ok()?;
        let height = usize::try_from((bottom.ceil() as i32).min(size.1 as i32) - y).ok()?;
        (width > 0 && height > 0).then(|| Self {
            x,
            y,
            width,
            height,
            values: vec![0.0; width * height],
        })
    }

    fn add(&mut self, x: i32, y: i32, value: f32) {
        let (x, y) = (x - self.x, y - self.y);
        if (0..self.width as i32).contains(&x) && (0..self.height as i32).contains(&y) {
            self.values[y as usize * self.width + x as usize] += value;
        }
    }

    /// Edges between pixels count in part, so neighbouring rectangles leave no seam.
    fn add_rect(&mut self, [left, top, right, bottom]: [f32; 4], value: f32) {
        let share = |low: f32, high: f32, pixel: i32| {
            (high.min(pixel as f32 + 1.0) - low.max(pixel as f32)).max(0.0)
        };
        let columns = (left.floor() as i32).max(self.x)
            ..(right.ceil() as i32).min(self.x + self.width as i32);
        let rows = (top.floor() as i32).max(self.y)
            ..(bottom.ceil() as i32).min(self.y + self.height as i32);
        for y in rows {
            let height = share(top, bottom, y);
            for x in columns.clone() {
                self.add(x, y, share(left, right, x) * height * value);
            }
        }
    }
}

trait OutlineFont {
    fn has(&self, letter: char) -> bool;
    fn advance(&self, letter: char, next: Option<char>, size: f32) -> f32;
    fn draw(&self, letter: char, size: f32, left: f32, top: f32, mask: &mut Mask);
}

impl<F: Font> OutlineFont for F {
    fn has(&self, letter: char) -> bool {
        self.glyph_id(letter).0 != 0
    }

    fn advance(&self, letter: char, next: Option<char>, size: f32) -> f32 {
        let font = self.as_scaled(PxScale::from(size));
        let id = font.glyph_id(letter);
        font.h_advance(id) + next.map_or(0.0, |next| font.kern(id, font.glyph_id(next)))
    }

    fn draw(&self, letter: char, size: f32, left: f32, top: f32, mask: &mut Mask) {
        let scale = PxScale::from(size);
        let baseline = top + self.as_scaled(scale).ascent();
        let glyph = self
            .glyph_id(letter)
            .with_scale_and_position(scale, ab_glyph::point(left, baseline));
        if let Some(outline) = self.outline_glyph(glyph) {
            let corner = outline.px_bounds().min;
            outline.draw(|x, y, value| {
                mask.add(
                    corner.x as i32 + x as i32,
                    corner.y as i32 + y as i32,
                    value,
                );
            });
        }
    }
}

impl TextPainter {
    /// Without packs, the plain font stands in for that of the game.
    pub fn new(packs: Option<&AssetPackStack>) -> Self {
        Self {
            game: packs.map(game_font).unwrap_or_default(),
            plain: FontRef::try_from_slice(epaint_default_fonts::UBUNTU_LIGHT)
                .expect("the built-in font is valid"),
            files: HashMap::new(),
            last: None,
        }
    }

    /// Whether the text of a title can use this file.
    pub fn can_read(file: &std::path::Path) -> bool {
        std::fs::read(file).is_ok_and(|bytes| FontVec::try_from_vec(bytes).is_ok())
    }

    /// Draws the blocks over each other in their order, for a picture of `size`. `None` when
    /// nothing is visible. Drawing the same again costs nothing.
    pub fn draw(
        &mut self,
        size: (u32, u32),
        blocks: Vec<TextBlock>,
    ) -> Option<Arc<OverlayPicture>> {
        if blocks.is_empty() {
            self.last = None;
            return None;
        }
        if let Some(last) = &self.last
            && last.size == size
            && last.blocks == blocks
        {
            return last.picture.clone();
        }
        for file in blocks.iter().filter_map(|block| block.font_file.as_ref()) {
            if !self.files.contains_key(file) {
                let font = std::fs::read(file)
                    .ok()
                    .and_then(|bytes| FontVec::try_from_vec(bytes).ok());
                self.files.insert(file.clone(), font);
            }
        }
        let picture = self.paint(size, &blocks).map(Arc::new);
        self.last = Some(Drawn {
            size,
            blocks,
            picture: picture.clone(),
        });
        picture
    }

    fn lay_out(&self, block: &TextBlock) -> Vec<Line<'_>> {
        let own = match block.font {
            TitleFont::File => block
                .font_file
                .as_ref()
                .and_then(|file| self.files.get(file)?.as_ref()),
            _ => None,
        };
        let unit = block.line_height / PIXEL_LINE;
        let line = |text: &str| {
            let mut letters = Vec::new();
            let mut x = 0.0;
            let mut rest = text
                .chars()
                .filter(|letter| !letter.is_control())
                .peekable();
            while let Some(letter) = rest.next() {
                let game = (block.font == TitleFont::Minecraft)
                    .then(|| self.game.get(&letter))
                    .flatten();
                let (glyph, advance) = match game {
                    Some(glyph) => (Glyph::Pixels(glyph), glyph.advance * unit),
                    None => {
                        let font: &dyn OutlineFont = match own {
                            Some(font) if OutlineFont::has(font, letter) => font,
                            _ => &self.plain,
                        };
                        let next = rest.peek().copied();
                        let advance = font.advance(letter, next, block.line_height);
                        (Glyph::Outline(font, letter), advance)
                    }
                };
                letters.push(Placed { glyph, x });
                x += advance;
            }
            Line { letters, width: x }
        };
        block.text.lines().map(line).collect()
    }

    fn paint(&self, size: (u32, u32), blocks: &[TextBlock]) -> Option<OverlayPicture> {
        let laid_out: Vec<(&TextBlock, Vec<Line>, [f32; 4])> = blocks
            .iter()
            .filter(|block| block.opacity > 0.0 && block.line_height >= 1.0)
            .map(|block| {
                let lines = self.lay_out(block);
                let width = lines
                    .iter()
                    .fold(0.0, |most: f32, line| most.max(line.width));
                let height = lines.len() as f32 * block.line_height;
                let [x, y] = block.center;
                let area = [
                    x - width * 0.5,
                    y - height * 0.5,
                    x + width * 0.5,
                    y + height * 0.5,
                ];
                (block, lines, area)
            })
            .collect();
        // Letters can reach out of their line a little, and shadows do.
        let around = |block: &TextBlock, [left, top, right, bottom]: [f32; 4]| {
            let margin = block.line_height * 0.4;
            [left - margin, top - margin, right + margin, bottom + margin]
        };
        let whole = laid_out
            .iter()
            .filter(|(_, lines, _)| lines.iter().any(|line| !line.letters.is_empty()))
            .map(|(block, _, area)| around(block, *area))
            .reduce(|a, b| {
                [
                    a[0].min(b[0]),
                    a[1].min(b[1]),
                    a[2].max(b[2]),
                    a[3].max(b[3]),
                ]
            })?;
        let canvas = Mask::over(whole, size)?;
        let mut picture = OverlayPicture {
            x: canvas.x as u32,
            y: canvas.y as u32,
            width: canvas.width as u32,
            height: canvas.height as u32,
            rgba: vec![0; canvas.values.len() * 4],
        };
        for (block, lines, area) in &laid_out {
            let unit = block.line_height / PIXEL_LINE;
            let Some(mut letters) = Mask::over(around(block, *area), size) else {
                continue;
            };
            if block.plate {
                let [left, top, right, bottom] = *area;
                let mut plate = Mask::over(around(block, *area), size)?;
                plate.add_rect([left - unit, top - unit, right + unit, bottom], 1.0);
                blend(&mut picture, &plate, [0; 3], block.opacity * 0.25);
            }
            let middle = (area[0] + area[2]) * 0.5;
            for (index, line) in lines.iter().enumerate() {
                let left = middle - line.width * 0.5;
                let top = area[1] + index as f32 * block.line_height;
                for letter in &line.letters {
                    match &letter.glyph {
                        Glyph::Pixels(glyph) => {
                            glyph.draw(left + letter.x, top, unit, &mut letters)
                        }
                        Glyph::Outline(font, value) => {
                            font.draw(
                                *value,
                                block.line_height,
                                left + letter.x,
                                top,
                                &mut letters,
                            );
                        }
                    }
                }
            }
            if block.shadow {
                let offset = unit.round().max(1.0) as i32;
                letters.x += offset;
                letters.y += offset;
                let dark = block.color.map(|value| value / 4);
                blend(&mut picture, &letters, dark, block.opacity);
                letters.x -= offset;
                letters.y -= offset;
            }
            blend(&mut picture, &letters, block.color, block.opacity);
        }
        Some(picture)
    }
}

impl PixelGlyph {
    fn draw(&self, left: f32, top: f32, unit: f32, mask: &mut Mask) {
        let step = unit * self.scale;
        let top = top + (7.0 - self.ascent) * unit;
        let [width, height] = self.size;
        for row in 0..height {
            let mut column = 0;
            while column < width {
                let value = self.coverage[row * width + column];
                let start = column;
                while column < width && self.coverage[row * width + column] == value {
                    column += 1;
                }
                if value > 0 {
                    mask.add_rect(
                        [
                            left + start as f32 * step,
                            top + row as f32 * step,
                            left + column as f32 * step,
                            top + (row + 1) as f32 * step,
                        ],
                        f32::from(value) / 255.0,
                    );
                }
            }
        }
    }
}

fn blend(picture: &mut OverlayPicture, mask: &Mask, color: [u8; 3], opacity: f32) {
    let (width, height) = (picture.width as i32, picture.height as i32);
    for row in 0..mask.height {
        let y = mask.y + row as i32 - picture.y as i32;
        if !(0..height).contains(&y) {
            continue;
        }
        for column in 0..mask.width {
            let x = mask.x + column as i32 - picture.x as i32;
            let alpha = mask.values[row * mask.width + column].min(1.0) * opacity;
            if alpha <= 0.0 || !(0..width).contains(&x) {
                continue;
            }
            let pixel = (y * width + x) as usize * 4;
            let under = &mut picture.rgba[pixel..pixel + 4];
            for (value, new) in under.iter_mut().zip([color[0], color[1], color[2], 255]) {
                let mixed = f32::from(new) * alpha + f32::from(*value) * (1.0 - alpha);
                *value = mixed.round() as u8;
            }
        }
    }
}

fn game_font(packs: &AssetPackStack) -> HashMap<char, PixelGlyph> {
    let mut glyphs = HashMap::new();
    // The first provider that knows a letter wins.
    for name in ["include/default", "default"] {
        let Some(font) = packs
            .read_text(&format!("assets/minecraft/font/{name}.json"))
            .and_then(|text| serde_json::from_str::<FontJson>(&text).ok())
        else {
            continue;
        };
        for provider in font.providers {
            if provider.kind.ends_with("bitmap") {
                read_bitmap(packs, &provider, &mut glyphs);
            }
        }
    }
    if !glyphs.is_empty() {
        glyphs.insert(
            ' ',
            PixelGlyph {
                size: [0, 0],
                coverage: Vec::new(),
                scale: 1.0,
                ascent: 7.0,
                advance: 4.0,
            },
        );
    }
    glyphs
}

fn read_bitmap(
    packs: &AssetPackStack,
    provider: &Provider,
    glyphs: &mut HashMap<char, PixelGlyph>,
) -> Option<()> {
    let file = provider.file.as_ref()?;
    let path = texture_id_to_asset_path(file.trim_end_matches(".png"));
    let picture = decode_first_frame_rgba(&packs.read_bytes(&path)?)?;
    let columns = provider.chars.first()?.chars().count();
    let width = picture.width() as usize / columns.max(1);
    let height = picture.height() as usize / provider.chars.len();
    if width == 0 || height == 0 {
        return None;
    }
    let scale = provider.height / height as f32;
    for (row, letters) in provider.chars.iter().enumerate() {
        for (column, letter) in letters.chars().enumerate().take(columns) {
            if matches!(letter, '\0' | ' ') || glyphs.contains_key(&letter) {
                continue;
            }
            let at = |x: usize, y: usize| {
                picture.get_pixel((column * width + x) as u32, (row * height + y) as u32)[3]
            };
            let used = (0..width)
                .rev()
                .find(|x| (0..height).any(|y| at(*x, y) > 0))
                .map_or(0, |last| last + 1);
            let coverage = (0..height)
                .flat_map(|y| (0..used).map(move |x| (x, y)))
                .map(|(x, y)| at(x, y))
                .collect();
            glyphs.insert(
                letter,
                PixelGlyph {
                    size: [used, height],
                    coverage,
                    scale,
                    ascent: provider.ascent,
                    advance: (used as f32 * scale).round() + 1.0,
                },
            );
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use image::{Rgba, RgbaImage};

    use super::*;

    fn block(text: &str, font: TitleFont) -> TextBlock {
        TextBlock {
            text: text.into(),
            center: [50.0, 30.0],
            line_height: 18.0,
            color: [255, 200, 100],
            opacity: 1.0,
            font,
            font_file: None,
            shadow: false,
            plate: false,
        }
    }

    /// Knows only "I", a line three pixels high.
    fn packs() -> AssetPackStack {
        let mut letters = Vec::new();
        RgbaImage::from_fn(8, 8, |x, y| {
            Rgba([255, 255, 255, if x == 0 && y < 3 { 255 } else { 0 }])
        })
        .write_to(
            &mut std::io::Cursor::new(&mut letters),
            image::ImageFormat::Png,
        )
        .unwrap();
        let json = br#"{"providers":[{"type":"bitmap","file":"minecraft:font/a.png","ascent":7,"chars":["I"]}]}"#;
        let files = [
            ("assets/minecraft/font/include/default.json", json.to_vec()),
            ("assets/minecraft/textures/font/a.png", letters),
        ];
        let mut packs = AssetPackStack::new();
        let files = files.into_iter().map(|(path, bytes)| (path.into(), bytes));
        packs.push_memory_layer("test", files.collect(), false);
        packs
    }

    #[test]
    fn game_letters_are_sharp() {
        let mut painter = TextPainter::new(Some(&packs()));
        let picture = painter
            .draw((100, 60), vec![block("I", TitleFont::Minecraft)])
            .unwrap();
        let lit: Vec<&[u8]> = (picture.rgba.chunks(4)).filter(|p| p[3] > 0).collect();
        // Each pixel of the font is two pixels wide and high.
        assert_eq!(lit.len(), 2 * 6);
        assert!(lit.iter().all(|pixel| *pixel == [255, 200, 100, 255]));
        let again = painter.draw((100, 60), vec![block("I", TitleFont::Minecraft)]);
        assert!(Arc::ptr_eq(&again.unwrap(), &picture));
    }

    #[test]
    fn other_letters_and_lines_use_the_plain_font() {
        let mut painter = TextPainter::new(Some(&packs()));
        let mut area = |text: &str, font| {
            let picture = painter.draw((100, 60), vec![block(text, font)]).unwrap();
            (
                picture.width,
                picture.height,
                picture.rgba.iter().any(|v| *v > 0),
            )
        };
        let one = area("Wide", TitleFont::Minecraft);
        let two = area("Wide\nI", TitleFont::Plain);
        assert!(one.2 && two.2);
        assert!(two.1 > one.1);
        assert!(
            painter
                .draw((100, 60), vec![block(" ", TitleFont::Plain)])
                .is_some()
        );
        assert!(
            painter
                .draw((100, 60), vec![block("", TitleFont::Plain)])
                .is_none()
        );
        let mut outside = block("I", TitleFont::Plain);
        outside.center = [-400.0, 30.0];
        assert!(painter.draw((100, 60), vec![outside]).is_none());
    }

    #[test]
    fn half_visible_text_keeps_its_color_multiplied() {
        let mut painter = TextPainter::new(Some(&packs()));
        let mut faint = block("I", TitleFont::Minecraft);
        faint.opacity = 0.5;
        faint.plate = true;
        let picture = painter.draw((100, 60), vec![faint]).unwrap();
        let brightest = picture.rgba.chunks(4).max_by_key(|pixel| pixel[0]).unwrap();
        // Black at an eighth lies below.
        assert_eq!(brightest, [128, 100, 50, 144]);
    }
}
