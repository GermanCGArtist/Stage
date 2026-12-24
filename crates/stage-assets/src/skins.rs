//! Minecraft 64x64 player skin loader, legacy 64x32 upgrader, and cached skin bank.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use hashbrown::HashMap;
use image::{GenericImageView, ImageFormat, Rgba, RgbaImage};

use crate::items::Pictures;
use crate::packs::AssetPackStack;
use stage_types::shape::TexturedShape;

/// Width & height of normalized modern Minecraft player skins.
pub const SKIN_SIZE: u32 = 64;
/// Exact byte length of one normalized 64x64 RGBA8 player skin (`64 * 64 * 4`).
pub const SKIN_RGBA_BYTES: usize = (SKIN_SIZE * SKIN_SIZE * 4) as usize;

/// One normalized 64x64 RGBA8 player skin entry inside [`PlayerSkinBank`].
#[derive(Debug, Clone)]
pub struct PlayerSkinTexture {
    pub id: u32,
    /// Lookup key: `"steve"`, `"alex"`, vanilla name (e.g. `"ari"`), or lowercase skin hash.
    pub key: String,
    /// Normalized 64x64 RGBA8 pixels (`16_384` bytes).
    pub rgba64x64: Vec<u8>,
    /// True if this skin uses slim 3px arms by default.
    pub slim_default: bool,
}

/// Bank of 64x64 Minecraft player skins:
/// - Index `0`: default wide Steve (`key = "steve"`)
/// - Index `1`: default slim Alex (`key = "alex"`)
/// - Indices `2..`: additional vanilla default skins + local cached player skins (by hash).
///
/// Supports O(1) lazy on-demand loading from `.minecraft/assets/skins` and ModsUndBots's
/// shared skin cache (`<root>/<hash[0..2]>/<hash>`) without walking tens of thousands of files
/// at startup.
#[derive(Debug, Clone)]
pub struct PlayerSkinBank {
    pub skins: Vec<PlayerSkinTexture>,
    key_to_id: HashMap<String, u32>,
    username_to_key: HashMap<String, String>,
    cache_roots: Vec<PathBuf>,
    revision: u64,
    /// Where items are read from.
    packs: Option<Arc<AssetPackStack>>,
    shapes: HashMap<String, Option<Arc<TexturedShape>>>,
}

impl Default for PlayerSkinBank {
    fn default() -> Self {
        Self::new_procedural()
    }
}

impl PlayerSkinBank {
    /// Default wide Steve index (`0`).
    pub const fn default_steve_index() -> u32 {
        0
    }

    /// Default slim Alex index (`1`).
    pub const fn default_alex_index() -> u32 {
        1
    }

    /// Creates a minimal skin bank with procedural Steve (index 0) and Alex (index 1).
    pub fn new_procedural() -> Self {
        let mut bank = Self {
            skins: Vec::with_capacity(32),
            key_to_id: HashMap::new(),
            username_to_key: HashMap::new(),
            cache_roots: default_skin_cache_roots(),
            revision: 1,
            packs: None,
            shapes: HashMap::new(),
        };
        bank.insert_or_replace("steve", procedural_default_skin(false), false);
        bank.insert_or_replace("alex", procedural_default_skin(true), true);
        bank
    }

    /// Monotonic revision incremented whenever new skins are loaded into the bank.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Number of loaded skins in the bank.
    pub fn len(&self) -> usize {
        self.skins.len()
    }

    pub fn is_empty(&self) -> bool {
        self.skins.is_empty()
    }

    /// Returns the skin cache search directories configured for lazy hash lookups.
    pub fn cache_roots(&self) -> &[PathBuf] {
        &self.cache_roots
    }

    /// Appends an extra skin cache directory (useful for custom launcher paths or unit tests).
    pub fn add_cache_root(&mut self, root: impl Into<PathBuf>) {
        let p = root.into();
        if !self.cache_roots.contains(&p) {
            self.cache_roots.push(p);
        }
    }

    /// Associates a Minecraft username (case-insensitive) with a skin key/hash.
    pub fn bind_username(&mut self, username: &str, skin_key_or_hash: &str) {
        let uname = username.trim().to_ascii_lowercase();
        let norm_key = normalize_skin_hash(skin_key_or_hash);
        if !uname.is_empty() && !norm_key.is_empty() {
            self.username_to_key.insert(uname, norm_key);
        }
    }

    /// Inserts or replaces a skin texture by normalized key. Returns its `u32` layer index.
    pub fn insert_or_replace(&mut self, key: &str, rgba64x64: Vec<u8>, slim_default: bool) -> u32 {
        debug_assert_eq!(rgba64x64.len(), SKIN_RGBA_BYTES);
        self.insert(normalize_skin_hash(key), rgba64x64, slim_default)
    }

    fn insert(&mut self, norm: String, rgba64x64: Vec<u8>, slim_default: bool) -> u32 {
        if let Some(&existing_id) = self.key_to_id.get(&norm) {
            if let Some(slot) = self.skins.get_mut(existing_id as usize) {
                slot.rgba64x64 = rgba64x64;
                slot.slim_default = slim_default;
                self.revision += 1;
            }
            return existing_id;
        }
        let id = self.skins.len() as u32;
        self.skins.push(PlayerSkinTexture {
            id,
            key: norm.clone(),
            rgba64x64,
            slim_default,
        });
        self.key_to_id.insert(norm, id);
        self.revision += 1;
        id
    }

    /// The game files that pictures come from.
    pub fn packs(&self) -> Option<&Arc<AssetPackStack>> {
        self.packs.as_ref()
    }

    /// Model of an item by its name without `minecraft:`. Its pictures join the bank.
    pub fn item_shape(&mut self, name: &str) -> Option<Arc<TexturedShape>> {
        self.read_shape(name, crate::items::item_shape)
    }

    /// A model from the game files, for example `block/item_frame`.
    pub fn model_shape(&mut self, model: &str) -> Option<Arc<TexturedShape>> {
        self.read_shape(model, crate::items::model_shape)
    }

    /// A model that was read before.
    pub fn shape(&self, name: &str) -> Option<Arc<TexturedShape>> {
        self.shapes.get(name).cloned().flatten()
    }

    fn read_shape(
        &mut self,
        name: &str,
        read: fn(&AssetPackStack, &str) -> Option<(TexturedShape, Pictures)>,
    ) -> Option<Arc<TexturedShape>> {
        if let Some(known) = self.shapes.get(name) {
            return known.clone();
        }
        let read = self.packs.as_ref().and_then(|packs| read(packs, name));
        let shape = read.map(|(shape, pictures)| {
            for (key, picture) in pictures {
                self.insert(key.to_ascii_lowercase(), picture, false);
            }
            Arc::new(shape)
        });
        self.shapes.insert(name.to_owned(), shape.clone());
        shape
    }

    /// Looks up an already-loaded skin index without touching disk.
    pub fn resolve_index(
        &self,
        skin_hash: Option<&str>,
        username: Option<&str>,
        slim_arms: bool,
    ) -> u32 {
        if let Some(raw_hash) = skin_hash {
            let norm = normalize_skin_hash(raw_hash);
            if let Some(&id) = self.key_to_id.get(&norm) {
                return id;
            }
        }
        if let Some(name) = username {
            let uname = name.trim().to_ascii_lowercase();
            if let Some(mapped_key) = self.username_to_key.get(&uname)
                && let Some(&id) = self.key_to_id.get(mapped_key)
            {
                return id;
            }
            if let Some(&id) = self.key_to_id.get(&uname) {
                return id;
            }
        }
        if slim_arms {
            Self::default_alex_index()
        } else {
            Self::default_steve_index()
        }
    }

    /// Ensures the cached skin file for `skin_hash` (or Mojang texture URL) is decoded from
    /// local launcher skin caches (`<root>/<h[0..2]>/<h>`) and loaded into the bank.
    /// Returns `Some((skin_id, newly_loaded))` if found.
    pub fn ensure_skin_loaded(&mut self, skin_hash: &str, slim_arms: bool) -> Option<(u32, bool)> {
        let norm = normalize_skin_hash(skin_hash);
        if norm.is_empty() {
            return None;
        }
        if let Some(&id) = self.key_to_id.get(&norm) {
            return Some((id, false));
        }

        let bytes = read_cached_skin_bytes(&self.cache_roots, &norm)?;
        let rgba = decode_and_normalize_skin(&bytes)?;
        let id = self.insert_or_replace(&norm, rgba, slim_arms);
        Some((id, true))
    }

    /// Resolves a player's skin index, lazily loading the skin from disk if `skin_hash` is
    /// present in local launcher caches. Returns `(skin_index, bank_was_updated)`.
    pub fn resolve_or_load(
        &mut self,
        skin_hash: Option<&str>,
        username: Option<&str>,
        slim_arms: bool,
    ) -> (u32, bool) {
        if let Some(raw_hash) = skin_hash
            && let Some((id, newly_loaded)) = self.ensure_skin_loaded(raw_hash, slim_arms)
        {
            if let Some(name) = username {
                self.bind_username(name, raw_hash);
            }
            return (id, newly_loaded);
        }
        (self.resolve_index(skin_hash, username, slim_arms), false)
    }

    /// Preloads up to `max_files` cached skins from a specific directory (e.g. small ModsUndBots
    /// shared skin cache). Does not walk massive `.minecraft` caches blindly.
    pub fn preload_cache_dir(&mut self, root: &Path, max_files: usize) -> usize {
        if !root.is_dir() || max_files == 0 {
            return 0;
        }
        let mut loaded = 0usize;
        let Ok(subdirs) = std::fs::read_dir(root) else {
            return 0;
        };
        for entry in subdirs.flatten() {
            if loaded >= max_files {
                break;
            }
            let p = entry.path();
            if p.is_dir() {
                let Ok(files) = std::fs::read_dir(&p) else {
                    continue;
                };
                for f in files.flatten() {
                    if loaded >= max_files {
                        break;
                    }
                    if self.try_preload_file(&f.path()) {
                        loaded += 1;
                    }
                }
            } else if p.is_file() && self.try_preload_file(&p) {
                loaded += 1;
            }
        }
        loaded
    }

    fn try_preload_file(&mut self, path: &Path) -> bool {
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            return false;
        };
        let norm = normalize_skin_hash(stem);
        if norm.len() < 8 || self.key_to_id.contains_key(&norm) {
            return false;
        }
        let Ok(bytes) = std::fs::read(path) else {
            return false;
        };
        let Some(rgba) = decode_and_normalize_skin(&bytes) else {
            return false;
        };
        self.insert_or_replace(&norm, rgba, false);
        true
    }

    /// Packs all loaded 64x64 RGBA8 skins sequentially into one contiguous buffer suitable
    /// for uploading as a `64x64xN` GPU `Texture2DArray`.
    pub fn as_packed_rgba_array(&self) -> (u32, Vec<u8>) {
        let count = self.skins.len() as u32;
        let mut out = Vec::with_capacity(self.skins.len() * SKIN_RGBA_BYTES);
        for skin in &self.skins {
            out.extend_from_slice(&skin.rgba64x64);
        }
        (count, out)
    }
}

/// Loads default player skins (`wide/steve.png`, `slim/alex.png`, plus additional vanilla
/// default skins) from an optional vanilla client JAR and preloads the small ModsUndBots
/// local skin cache while wiring `.minecraft/assets/skins` for O(1) lazy lookups.
pub fn load_player_skins(vanilla_jar: Option<&Path>) -> PlayerSkinBank {
    let mut stack = AssetPackStack::new();
    if let Some(jar_path) = vanilla_jar {
        let _ = stack.push_vanilla_jar(jar_path);
    }
    load_player_skins_from_packs(&Arc::new(stack))
}

/// Loads default player skins from an already-opened [`AssetPackStack`] (so resource pack
/// overrides of `steve.png` / `alex.png` are respected!) and registers local launcher skin caches.
pub fn load_player_skins_from_packs(packs: &Arc<AssetPackStack>) -> PlayerSkinBank {
    let mut bank = PlayerSkinBank::new_procedural();
    bank.packs = Some(Arc::clone(packs));

    // Load wide Steve -> index 0, slim Alex -> index 1
    if let Some(bytes) = packs
        .read_bytes("assets/minecraft/textures/entity/player/wide/steve.png")
        .or_else(|| packs.read_bytes("assets/minecraft/textures/entity/steve.png"))
        && let Some(rgba) = decode_and_normalize_skin(&bytes)
    {
        bank.insert_or_replace("steve", rgba, false);
    }

    if let Some(bytes) = packs
        .read_bytes("assets/minecraft/textures/entity/player/slim/alex.png")
        .or_else(|| packs.read_bytes("assets/minecraft/textures/entity/alex.png"))
        && let Some(rgba) = decode_and_normalize_skin(&bytes)
    {
        bank.insert_or_replace("alex", rgba, true);
    }

    // Load other modern vanilla default skins (ari, efe, kai, makena, noor, sunny, zuri)
    const EXTRA_VANILLA: &[(&str, &str, bool)] = &[
        (
            "ari",
            "assets/minecraft/textures/entity/player/wide/ari.png",
            false,
        ),
        (
            "efe",
            "assets/minecraft/textures/entity/player/slim/efe.png",
            true,
        ),
        (
            "kai",
            "assets/minecraft/textures/entity/player/wide/kai.png",
            false,
        ),
        (
            "makena",
            "assets/minecraft/textures/entity/player/slim/makena.png",
            true,
        ),
        (
            "noor",
            "assets/minecraft/textures/entity/player/slim/noor.png",
            true,
        ),
        (
            "sunny",
            "assets/minecraft/textures/entity/player/wide/sunny.png",
            false,
        ),
        (
            "zuri",
            "assets/minecraft/textures/entity/player/wide/zuri.png",
            false,
        ),
    ];
    for &(name, rel_path, slim) in EXTRA_VANILLA {
        if let Some(bytes) = packs.read_bytes(rel_path)
            && let Some(rgba) = decode_and_normalize_skin(&bytes)
        {
            bank.insert_or_replace(name, rgba, slim);
        }
    }

    // Preload small ModsUndBots skin cache eagerly (typically ~20 bot skins)
    for root in default_mub_skin_cache_roots() {
        bank.preload_cache_dir(&root, 64);
    }

    bank
}

/// Returns default local launcher skin cache directories (ModsUndBots first, then `.minecraft`).
pub fn default_skin_cache_roots() -> Vec<PathBuf> {
    let mut roots = default_mub_skin_cache_roots();

    #[cfg(target_os = "windows")]
    {
        if let Ok(app_data) = std::env::var("APPDATA") {
            roots.push(
                PathBuf::from(&app_data)
                    .join(".minecraft")
                    .join("assets")
                    .join("skins"),
            );
            roots.push(
                PathBuf::from(&app_data)
                    .join("ModrinthApp")
                    .join("meta")
                    .join("assets")
                    .join("skins"),
            );
        }
    }

    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            let app_support = PathBuf::from(&home)
                .join("Library")
                .join("Application Support");
            roots.push(app_support.join("minecraft").join("assets").join("skins"));
            roots.push(
                app_support
                    .join("ModrinthApp")
                    .join("meta")
                    .join("assets")
                    .join("skins"),
            );
        }
    }

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        if let Ok(home) = std::env::var("HOME") {
            let home = PathBuf::from(&home);
            roots.push(home.join(".minecraft").join("assets").join("skins"));
            roots.push(
                home.join(".local")
                    .join("share")
                    .join("ModrinthApp")
                    .join("meta")
                    .join("assets")
                    .join("skins"),
            );
        }
    }

    roots
}

fn default_mub_skin_cache_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();

    #[cfg(target_os = "windows")]
    {
        if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
            roots.push(
                PathBuf::from(&local_app_data)
                    .join("ModsUndBots")
                    .join("ModsUndBots")
                    .join("data")
                    .join("shared")
                    .join("assets")
                    .join("skins"),
            );
            roots.push(
                PathBuf::from(&local_app_data)
                    .join("ModsUndBots")
                    .join("data")
                    .join("shared")
                    .join("assets")
                    .join("skins"),
            );
        }
    }

    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            roots.push(
                PathBuf::from(&home)
                    .join("Library")
                    .join("Application Support")
                    .join("ModsUndBots")
                    .join("data")
                    .join("shared")
                    .join("assets")
                    .join("skins"),
            );
        }
    }

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        if let Ok(home) = std::env::var("HOME") {
            roots.push(
                PathBuf::from(&home)
                    .join(".local")
                    .join("share")
                    .join("ModsUndBots")
                    .join("data")
                    .join("shared")
                    .join("assets")
                    .join("skins"),
            );
        }
    }

    roots
}

/// Normalizes a skin hash or Mojang texture URL (`http://textures.minecraft.net/texture/<hash>`)
/// to a lowercase trimmed key.
pub fn normalize_skin_hash(raw: &str) -> String {
    let trimmed = raw.trim();
    let tail = trimmed.rsplit('/').next().unwrap_or(trimmed);
    let no_ext = tail.strip_suffix(".png").unwrap_or(tail);
    no_ext.to_ascii_lowercase()
}

fn read_cached_skin_bytes(roots: &[PathBuf], norm_hash: &str) -> Option<Vec<u8>> {
    if norm_hash.len() < 2 {
        return None;
    }
    let prefix = &norm_hash[..2];
    for root in roots {
        let direct = root.join(prefix).join(norm_hash);
        if direct.is_file()
            && let Ok(bytes) = std::fs::read(&direct)
        {
            return Some(bytes);
        }
        let with_png = root.join(prefix).join(format!("{norm_hash}.png"));
        if with_png.is_file()
            && let Ok(bytes) = std::fs::read(&with_png)
        {
            return Some(bytes);
        }
        let flat = root.join(norm_hash);
        if flat.is_file()
            && let Ok(bytes) = std::fs::read(&flat)
        {
            return Some(bytes);
        }
        let flat_png = root.join(format!("{norm_hash}.png"));
        if flat_png.is_file()
            && let Ok(bytes) = std::fs::read(&flat_png)
        {
            return Some(bytes);
        }
    }
    None
}

/// Decodes a PNG skin (64x64, legacy 64x32, or HD 128x128/128x64) and normalizes it to
/// an exact 64x64 RGBA8 buffer (`16_384` bytes).
pub fn decode_and_normalize_skin(bytes: &[u8]) -> Option<Vec<u8>> {
    let dyn_img = image::load_from_memory_with_format(bytes, ImageFormat::Png)
        .or_else(|_| image::load_from_memory(bytes))
        .ok()?;
    let (w, h) = dyn_img.dimensions();
    if w == 0 || h == 0 {
        return None;
    }
    let rgba = dyn_img.to_rgba8();
    Some(normalize_skin_image(&rgba).into_raw())
}

/// Normalizes any decoded skin image (64x64, legacy 64x32, or scaled multiples) into 64x64 RGBA8.
/// For legacy 64x32 skins, mirrors right leg -> left leg and right arm -> left arm per
/// Minecraft's `SkinTextureDownloader.processLegacySkin` specification.
pub fn normalize_skin_image(src: &RgbaImage) -> RgbaImage {
    let (w, h) = src.dimensions();
    if w == 64 && h == 64 {
        return src.clone();
    }

    // Legacy 2:1 aspect ratio (64x32, 128x64, etc.)
    if w == h * 2 {
        let legacy64x32 = if w == 64 && h == 32 {
            src.clone()
        } else {
            image::imageops::resize(src, 64, 32, image::imageops::FilterType::Nearest)
        };
        return upgrade_legacy_64x32(&legacy64x32);
    }

    image::imageops::resize(src, 64, 64, image::imageops::FilterType::Nearest)
}

/// Converts a legacy 64x32 Minecraft skin into a modern 64x64 skin by copying the top half
/// and mirroring the right leg (`0..16, 16..32`) -> left leg (`16..32, 48..64`) and
/// right arm (`40..56, 16..32`) -> left arm (`32..48, 48..64`).
pub fn upgrade_legacy_64x32(src: &RgbaImage) -> RgbaImage {
    let mut dst = RgbaImage::from_pixel(64, 64, Rgba([0, 0, 0, 0]));

    // Copy top 64x32 verbatim
    for y in 0..32 {
        for x in 0..64 {
            dst.put_pixel(x, y, *src.get_pixel(x, y));
        }
    }

    // Mirror Right Leg -> Left Leg (each 4x4/4x12 UV face flipped horizontally)
    copy_flipped_rect(src, &mut dst, 4, 16, 20, 48, 4, 4); // top
    copy_flipped_rect(src, &mut dst, 8, 16, 24, 48, 4, 4); // bottom
    copy_flipped_rect(src, &mut dst, 0, 20, 24, 52, 4, 12); // outer <-> inner
    copy_flipped_rect(src, &mut dst, 4, 20, 20, 52, 4, 12); // front
    copy_flipped_rect(src, &mut dst, 8, 20, 16, 52, 4, 12); // inner <-> outer
    copy_flipped_rect(src, &mut dst, 12, 20, 28, 52, 4, 12); // back

    // Mirror Right Arm -> Left Arm
    copy_flipped_rect(src, &mut dst, 44, 16, 36, 48, 4, 4); // top
    copy_flipped_rect(src, &mut dst, 48, 16, 40, 48, 4, 4); // bottom
    copy_flipped_rect(src, &mut dst, 40, 20, 40, 52, 4, 12); // outer <-> inner
    copy_flipped_rect(src, &mut dst, 44, 20, 36, 52, 4, 12); // front
    copy_flipped_rect(src, &mut dst, 48, 20, 32, 52, 4, 12); // inner <-> outer
    copy_flipped_rect(src, &mut dst, 52, 20, 44, 52, 4, 12); // back

    // Clear opaque black alpha on legacy base regions (head/torso/limbs)
    for y in 0..32 {
        for x in 0..64 {
            // Keep hat overlay (32..64, 0..16) transparency intact
            if x >= 32 && y < 16 {
                continue;
            }
            let mut p = *dst.get_pixel(x, y);
            p[3] = 255;
            dst.put_pixel(x, y, p);
        }
    }

    dst
}

#[allow(clippy::too_many_arguments)]
fn copy_flipped_rect(
    src: &RgbaImage,
    dst: &mut RgbaImage,
    sx: u32,
    sy: u32,
    dx: u32,
    dy: u32,
    w: u32,
    h: u32,
) {
    for y in 0..h {
        for x in 0..w {
            let mut p = *src.get_pixel(sx + (w - 1 - x), sy + y);
            p[3] = 255;
            dst.put_pixel(dx + x, dy + y, p);
        }
    }
}

/// Generates a clean procedural 64x64 Steve/Alex fallback skin when no vanilla JAR is present.
pub fn procedural_default_skin(slim_alex: bool) -> Vec<u8> {
    let mut img = RgbaImage::from_pixel(64, 64, Rgba([0, 0, 0, 0]));
    let (skin_tone, hair, shirt, pants, shoes, eyes) = if slim_alex {
        (
            Rgba([241, 203, 174, 255]),
            Rgba([206, 118, 49, 255]),
            Rgba([92, 148, 62, 255]),
            Rgba([88, 72, 54, 255]),
            Rgba([62, 52, 44, 255]),
            Rgba([64, 130, 64, 255]),
        )
    } else {
        (
            Rgba([198, 150, 118, 255]),
            Rgba([54, 38, 26, 255]),
            Rgba([28, 158, 168, 255]),
            Rgba([52, 60, 128, 255]),
            Rgba([64, 64, 68, 255]),
            Rgba([72, 62, 142, 255]),
        )
    };

    // Head base (0..32, 0..16)
    fill_rect(&mut img, 0, 0, 32, 16, skin_tone);
    // Hair top + back + sides
    fill_rect(&mut img, 8, 0, 8, 8, hair);
    fill_rect(&mut img, 24, 8, 8, 8, hair);
    fill_rect(&mut img, 0, 8, 8, 3, hair);
    fill_rect(&mut img, 16, 8, 8, 3, hair);
    fill_rect(&mut img, 8, 8, 8, 2, hair);
    // Eyes on front face (8..16, 8..16)
    img.put_pixel(9, 12, Rgba([245, 245, 245, 255]));
    img.put_pixel(10, 12, eyes);
    img.put_pixel(13, 12, eyes);
    img.put_pixel(14, 12, Rgba([245, 245, 245, 255]));

    // Torso (16..40, 16..32)
    fill_rect(&mut img, 16, 16, 24, 16, shirt);

    // Right & Left Legs
    fill_rect(&mut img, 0, 16, 16, 16, pants);
    fill_rect(&mut img, 0, 29, 16, 3, shoes);
    fill_rect(&mut img, 16, 48, 16, 16, pants);
    fill_rect(&mut img, 16, 61, 16, 3, shoes);

    // Right & Left Arms
    fill_rect(&mut img, 40, 16, 16, 16, skin_tone);
    fill_rect(&mut img, 40, 16, 16, 8, shirt);
    fill_rect(&mut img, 32, 48, 16, 16, skin_tone);
    fill_rect(&mut img, 32, 48, 16, 8, shirt);

    img.into_raw()
}

fn fill_rect(img: &mut RgbaImage, x0: u32, y0: u32, w: u32, h: u32, color: Rgba<u8>) {
    for y in y0..(y0 + h).min(img.height()) {
        for x in x0..(x0 + w).min(img.width()) {
            img.put_pixel(x, y, color);
        }
    }
}
