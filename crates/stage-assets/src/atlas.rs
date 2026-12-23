//! GPU-ready padded texture atlas builder with animated strip cropping and LabPBR support.

use hashbrown::HashMap;
use image::imageops::FilterType;
use image::{GenericImageView, ImageFormat, RgbaImage};

use crate::packs::{AssetPackStack, normalize_asset_path};

/// Reserved tile index 0: solid opaque white (`#FFFFFFFF`) used for untextured LOD faces.
pub const TILE_WHITE: u16 = 0;
/// Reserved tile index 1: magenta/black checkerboard fallback for missing textures.
pub const TILE_MISSING: u16 = 1;

/// Alpha transparency classification inferred from texture pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TileAlphaClass {
    Opaque,
    Cutout,
    Translucent,
}

/// Per-tile metadata computed while packing the atlas.
#[derive(Debug, Clone)]
pub struct AtlasTileMeta {
    pub tile_id: u16,
    pub texture_path: String,
    pub avg_color: [u8; 4],
    pub alpha_class: TileAlphaClass,
    pub has_normal: bool,
    pub has_specular: bool,
}

/// Uniform-grid GPU-ready texture atlas (with clamped edge padding per tile).
#[derive(Debug, Clone)]
pub struct TextureAtlas {
    pub width: u32,
    pub height: u32,
    pub tile_size: u32,
    pub padding: u32,
    pub tile_stride: u32,
    pub cols: u32,
    pub rows: u32,
    pub tile_count: u32,
    /// Packed sRGB RGBA8 albedo pixels (`width * height * 4`).
    pub albedo_rgba: Vec<u8>,
    /// Optional LabPBR normal map atlas (`_n.png`), same dimensions as `albedo_rgba`.
    pub normal_rgba: Option<Vec<u8>>,
    /// Optional LabPBR specular/roughness/emissive atlas (`_s.png`), same dimensions.
    pub specular_rgba: Option<Vec<u8>>,
}

impl TextureAtlas {
    /// Returns `[u0, v0, u1, v1]` normalized UV rect of the inner (unpadded) tile area.
    pub fn tile_uv_rect(&self, tile_id: u16) -> [f32; 4] {
        let idx = (tile_id as u32).min(self.tile_count.saturating_sub(1));
        let col = idx % self.cols.max(1);
        let row = idx / self.cols.max(1);
        let x0 = (col * self.tile_stride + self.padding) as f32;
        let y0 = (row * self.tile_stride + self.padding) as f32;
        let x1 = x0 + self.tile_size as f32;
        let y1 = y0 + self.tile_size as f32;
        let w = self.width.max(1) as f32;
        let h = self.height.max(1) as f32;
        [x0 / w, y0 / h, x1 / w, y1 / h]
    }
}

struct PendingTile {
    meta: AtlasTileMeta,
    albedo: RgbaImage,
    normal: Option<RgbaImage>,
    specular: Option<RgbaImage>,
}

/// Incrementally registers block textures from an [`AssetPackStack`] and packs them
/// into a padded uniform-grid [`TextureAtlas`].
pub struct AtlasBuilder {
    tile_size: u32,
    padding: u32,
    build_pbr: bool,
    path_to_id: HashMap<String, u16>,
    tiles: Vec<PendingTile>,
}

impl AtlasBuilder {
    pub fn new(tile_size: u32, padding: u32, build_pbr: bool) -> Self {
        let tile_size = tile_size.clamp(8, 128);
        let padding = padding.min(8);

        let mut builder = Self {
            tile_size,
            padding,
            build_pbr,
            path_to_id: HashMap::new(),
            tiles: Vec::new(),
        };

        // Tile 0: solid white
        let white_img =
            RgbaImage::from_pixel(tile_size, tile_size, image::Rgba([255, 255, 255, 255]));
        builder.tiles.push(PendingTile {
            meta: AtlasTileMeta {
                tile_id: TILE_WHITE,
                texture_path: "__builtin__/white".into(),
                avg_color: [255, 255, 255, 255],
                alpha_class: TileAlphaClass::Opaque,
                has_normal: false,
                has_specular: false,
            },
            albedo: white_img,
            normal: None,
            specular: None,
        });

        // Tile 1: missing texture magenta/black checkerboard
        let mut missing_img = RgbaImage::new(tile_size, tile_size);
        let half = (tile_size / 2).max(1);
        for y in 0..tile_size {
            for x in 0..tile_size {
                let checker = ((x / half) + (y / half)).is_multiple_of(2);
                let px = if checker {
                    image::Rgba([248, 0, 248, 255])
                } else {
                    image::Rgba([16, 16, 16, 255])
                };
                missing_img.put_pixel(x, y, px);
            }
        }
        builder.tiles.push(PendingTile {
            meta: AtlasTileMeta {
                tile_id: TILE_MISSING,
                texture_path: "__builtin__/missing".into(),
                avg_color: [160, 48, 160, 255],
                alpha_class: TileAlphaClass::Opaque,
                has_normal: false,
                has_specular: false,
            },
            albedo: missing_img,
            normal: None,
            specular: None,
        });

        builder
    }

    /// Registers a texture by relative asset path (e.g. `"assets/minecraft/textures/block/stone.png"`),
    /// returning its atlas `tile_id`. Returns `TILE_MISSING` if not found or unreadable.
    pub fn register_texture(&mut self, rel_path: &str, packs: &AssetPackStack) -> u16 {
        let norm = normalize_asset_path(rel_path);
        if let Some(&existing) = self.path_to_id.get(&norm) {
            return existing;
        }
        if self.tiles.len() >= u16::MAX as usize {
            return TILE_MISSING;
        }

        let Some((albedo_bytes, normal_bytes, specular_bytes)) = packs.read_texture_with_pbr(&norm)
        else {
            return TILE_MISSING;
        };

        let Some(albedo_raw) = decode_first_frame_rgba(&albedo_bytes) else {
            return TILE_MISSING;
        };
        let albedo = resize_tile(&albedo_raw, self.tile_size);
        let (avg_color, alpha_class) = analyze_tile(&albedo);

        let normal = if self.build_pbr {
            normal_bytes
                .as_deref()
                .and_then(decode_first_frame_rgba)
                .map(|img| resize_tile(&img, self.tile_size))
        } else {
            None
        };
        let specular = if self.build_pbr {
            specular_bytes
                .as_deref()
                .and_then(decode_first_frame_rgba)
                .map(|img| resize_tile(&img, self.tile_size))
        } else {
            None
        };

        let tile_id = self.tiles.len() as u16;
        let meta = AtlasTileMeta {
            tile_id,
            texture_path: norm.clone(),
            avg_color,
            alpha_class,
            has_normal: normal.is_some(),
            has_specular: specular.is_some(),
        };
        self.tiles.push(PendingTile {
            meta,
            albedo,
            normal,
            specular,
        });
        self.path_to_id.insert(norm, tile_id);
        tile_id
    }

    /// Registers an already-decoded RGBA tile directly (useful for procedural/synthetic textures & tests).
    pub fn register_rgba(&mut self, key: &str, img: RgbaImage) -> u16 {
        let norm = normalize_asset_path(key);
        if let Some(&existing) = self.path_to_id.get(&norm) {
            return existing;
        }
        let albedo = resize_tile(&img, self.tile_size);
        let (avg_color, alpha_class) = analyze_tile(&albedo);
        let tile_id = self.tiles.len() as u16;
        self.tiles.push(PendingTile {
            meta: AtlasTileMeta {
                tile_id,
                texture_path: norm.clone(),
                avg_color,
                alpha_class,
                has_normal: false,
                has_specular: false,
            },
            albedo,
            normal: None,
            specular: None,
        });
        self.path_to_id.insert(norm, tile_id);
        tile_id
    }

    /// Registers a cropped rectangle in the entity sheet's 64×64 model coordinates.
    /// An underlay supplies the sheet row and destination row for a piece needed
    /// behind the main crop, such as the base visible through a shulker lid.
    pub fn register_cropped_texture(
        &mut self,
        cache_key: &str,
        rel_path: &str,
        rect: [u32; 4],
        underlay: Option<[u32; 2]>,
        packs: &AssetPackStack,
    ) -> u16 {
        let norm_key = normalize_asset_path(cache_key);
        if let Some(&existing) = self.path_to_id.get(&norm_key) {
            return existing;
        }
        let Some(bytes) = packs.read_bytes(rel_path) else {
            return TILE_MISSING;
        };
        let Ok(dyn_img) = image::load_from_memory_with_format(&bytes, ImageFormat::Png)
            .or_else(|_| image::load_from_memory(&bytes))
        else {
            return TILE_MISSING;
        };
        let (w, h) = dyn_img.dimensions();
        let scale = if w == h && w.is_multiple_of(64) {
            (w / 64).max(1)
        } else {
            1
        };
        let [sx, sy, sw, sh] = rect.map(|n| n * scale);
        if sx >= w || sy >= h || sw == 0 || sh == 0 {
            return TILE_MISSING;
        }
        let cw = sw.min(w - sx);
        let ch = sh.min(h - sy);
        let mut cropped = dyn_img.crop_imm(sx, sy, cw, ch).to_rgba8();
        if let Some([sheet_y, dest_y]) = underlay {
            let sheet_y = sheet_y * scale;
            let dest_y = dest_y * scale;
            if sheet_y < h && dest_y < ch {
                let underlay_height = (ch - dest_y).min(h - sheet_y);
                let base = dyn_img
                    .crop_imm(sx, sheet_y, cw, underlay_height)
                    .to_rgba8();
                let mut composite = RgbaImage::new(cw, ch);
                image::imageops::overlay(&mut composite, &base, 0, i64::from(dest_y));
                image::imageops::overlay(&mut composite, &cropped, 0, 0);
                cropped = composite;
            }
        }
        self.register_rgba(&norm_key, cropped)
    }

    /// Returns metadata for an already-registered tile ID.
    pub fn tile_meta(&self, tile_id: u16) -> Option<&AtlasTileMeta> {
        self.tiles.get(tile_id as usize).map(|t| &t.meta)
    }

    /// Finalizes the uniform-grid padded GPU atlas and returns `(TextureAtlas, Vec<AtlasTileMeta>)`.
    pub fn build(self) -> (TextureAtlas, Vec<AtlasTileMeta>) {
        let tile_count = self.tiles.len() as u32;
        let tile_stride = self.tile_size + self.padding * 2;
        let cols = (tile_count as f64).sqrt().ceil().max(1.0) as u32;
        let rows = tile_count.div_ceil(cols).max(1);
        let width = cols * tile_stride;
        let height = rows * tile_stride;
        let pixel_bytes = (width as usize) * (height as usize) * 4;

        let mut albedo_rgba = vec![0u8; pixel_bytes];
        let mut normal_rgba = if self.build_pbr {
            let mut buf = vec![0u8; pixel_bytes];
            for px in buf.as_chunks_mut::<4>().0 {
                *px = [128, 128, 255, 255];
            }
            Some(buf)
        } else {
            None
        };
        let mut specular_rgba = if self.build_pbr {
            let mut buf = vec![0u8; pixel_bytes];
            for px in buf.as_chunks_mut::<4>().0 {
                *px = [0, 0, 0, 255];
            }
            Some(buf)
        } else {
            None
        };

        let mut metas = Vec::with_capacity(self.tiles.len());

        for (idx, tile) in self.tiles.into_iter().enumerate() {
            let col = (idx as u32) % cols;
            let row = (idx as u32) / cols;
            let ox = col * tile_stride;
            let oy = row * tile_stride;

            blit_padded(
                &tile.albedo,
                &mut albedo_rgba,
                width,
                ox,
                oy,
                self.tile_size,
                self.padding,
            );

            if let (Some(dst), Some(src)) = (normal_rgba.as_mut(), tile.normal.as_ref()) {
                blit_padded(src, dst, width, ox, oy, self.tile_size, self.padding);
            }
            if let (Some(dst), Some(src)) = (specular_rgba.as_mut(), tile.specular.as_ref()) {
                blit_padded(src, dst, width, ox, oy, self.tile_size, self.padding);
            }

            metas.push(tile.meta);
        }

        let atlas = TextureAtlas {
            width,
            height,
            tile_size: self.tile_size,
            padding: self.padding,
            tile_stride,
            cols,
            rows,
            tile_count,
            albedo_rgba,
            normal_rgba,
            specular_rgba,
        };
        (atlas, metas)
    }
}

/// Decodes a PNG from bytes and crops the first square frame if it is a tall animated strip.
pub fn decode_first_frame_rgba(bytes: &[u8]) -> Option<RgbaImage> {
    let dyn_img = image::load_from_memory_with_format(bytes, ImageFormat::Png)
        .or_else(|_| image::load_from_memory(bytes))
        .ok()?;
    let (w, h) = dyn_img.dimensions();
    if w == 0 || h == 0 {
        return None;
    }
    if h > w {
        // Tall animated Minecraft texture strip (e.g. water_still 16x512, lava_still 16x320)
        // Crop top square frame (0, 0, w, w).
        Some(dyn_img.crop_imm(0, 0, w, w).to_rgba8())
    } else if w > h && w % h == 0 {
        // Rare horizontal strip fallback
        Some(dyn_img.crop_imm(0, 0, h, h).to_rgba8())
    } else {
        Some(dyn_img.to_rgba8())
    }
}

fn resize_tile(img: &RgbaImage, tile_size: u32) -> RgbaImage {
    if img.width() == tile_size && img.height() == tile_size {
        return img.clone();
    }
    let filter = if img.width() < tile_size {
        // Crisp pixel-art upscaling
        FilterType::Nearest
    } else {
        FilterType::Triangle
    };
    image::imageops::resize(img, tile_size, tile_size, filter)
}

fn analyze_tile(img: &RgbaImage) -> ([u8; 4], TileAlphaClass) {
    let mut r_sum = 0u64;
    let mut g_sum = 0u64;
    let mut b_sum = 0u64;
    let mut a_sum = 0u64;
    let mut weight_sum = 0u64;

    let mut has_transparent = false;
    let mut has_semi_transparent = false;
    let total_px = (img.width() as u64) * (img.height() as u64);

    for px in img.pixels() {
        let [r, g, b, a] = px.0;
        a_sum += a as u64;
        if a < 16 {
            has_transparent = true;
        } else if a < 245 {
            has_semi_transparent = true;
        }
        if a > 0 {
            let w = a as u64;
            r_sum += (r as u64) * w;
            g_sum += (g as u64) * w;
            b_sum += (b as u64) * w;
            weight_sum += w;
        }
    }

    let avg_color = if weight_sum > 0 && total_px > 0 {
        [
            (r_sum / weight_sum).min(255) as u8,
            (g_sum / weight_sum).min(255) as u8,
            (b_sum / weight_sum).min(255) as u8,
            (a_sum / total_px).min(255) as u8,
        ]
    } else {
        [255, 255, 255, 0]
    };

    let alpha_class = if has_semi_transparent {
        TileAlphaClass::Translucent
    } else if has_transparent {
        TileAlphaClass::Cutout
    } else {
        TileAlphaClass::Opaque
    };

    (avg_color, alpha_class)
}

/// Copies `src` (`tile_size x tile_size`) into `dst` at `(ox, oy)` with a `padding`-pixel
/// clamped border on all sides and corners so GPU bilinear/mip sampling never bleeds.
fn blit_padded(
    src: &RgbaImage,
    dst: &mut [u8],
    atlas_width: u32,
    ox: u32,
    oy: u32,
    tile_size: u32,
    padding: u32,
) {
    let stride = tile_size + padding * 2;
    let max_coord = (tile_size as i32) - 1;
    let pad = padding as i32;

    for dy in 0..stride {
        let sy = ((dy as i32) - pad).clamp(0, max_coord) as u32;
        let atlas_y = oy + dy;
        for dx in 0..stride {
            let sx = ((dx as i32) - pad).clamp(0, max_coord) as u32;
            let atlas_x = ox + dx;
            let px = src.get_pixel(sx, sy).0;
            let dst_idx = ((atlas_y * atlas_width + atlas_x) as usize) * 4;
            dst[dst_idx..dst_idx + 4].copy_from_slice(&px);
        }
    }
}
