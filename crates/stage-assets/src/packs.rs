//! Layered resource pack stack supporting vanilla JARs, `.zip` resource packs,
//! unpacked folders, and LabPBR `_n.png` / `_s.png` companion maps.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{Context, Result};
use hashbrown::HashSet;
use zip::ZipArchive;

/// Raw PNG bytes for a texture and its optional LabPBR `_n.png` and `_s.png` companion maps.
pub type TexturePbrBytes = (Vec<u8>, Option<Vec<u8>>, Option<Vec<u8>>);

/// Summary metadata for a single layer in an [`AssetPackStack`].
#[derive(Debug, Clone)]
pub struct PackLayerInfo {
    pub name: String,
    pub path: PathBuf,
    pub is_vanilla: bool,
    pub is_zip: bool,
    pub has_lab_pbr: bool,
    pub size_bytes: u64,
    pub block_texture_count: usize,
}

enum PackSource {
    Zip {
        archive: Mutex<ZipArchive<File>>,
        entries: HashSet<String>,
    },
    Directory {
        root: PathBuf,
    },
    InMemory {
        entries: hashbrown::HashMap<String, Vec<u8>>,
    },
}

struct PackLayer {
    info: PackLayerInfo,
    source: PackSource,
}

/// Layered asset stack ordered from highest priority (index 0, top user resource pack)
/// down to lowest priority (last entry, vanilla client JAR).
pub struct AssetPackStack {
    layers: Vec<PackLayer>,
}

impl std::fmt::Debug for AssetPackStack {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list()
            .entries(self.layers.iter().map(|layer| &layer.info.name))
            .finish()
    }
}

impl Default for AssetPackStack {
    fn default() -> Self {
        Self::new()
    }
}

impl AssetPackStack {
    pub fn new() -> Self {
        Self { layers: Vec::new() }
    }

    /// Appends a vanilla client JAR as the lowest-priority base layer.
    pub fn push_vanilla_jar(&mut self, jar_path: impl AsRef<Path>) -> Result<()> {
        let layer = open_pack_layer(jar_path.as_ref(), true)?;
        self.layers.push(layer);
        Ok(())
    }

    /// Inserts a user resource pack (`.zip` or directory) at the top (highest priority)
    /// of the stack, overriding vanilla and any previously added lower packs.
    pub fn push_overlay_pack(&mut self, pack_path: impl AsRef<Path>) -> Result<()> {
        let layer = open_pack_layer(pack_path.as_ref(), false)?;
        self.layers.insert(0, layer);
        Ok(())
    }

    /// Appends an in-memory pack layer (primarily useful for tests or procedural overrides).
    pub fn push_memory_layer(
        &mut self,
        name: impl Into<String>,
        entries: hashbrown::HashMap<String, Vec<u8>>,
        highest_priority: bool,
    ) {
        let mut normalized = hashbrown::HashMap::with_capacity(entries.len());
        let mut has_lab_pbr = false;
        let mut block_texture_count = 0usize;
        let mut size_bytes = 0u64;

        for (k, v) in entries {
            let nk = normalize_asset_path(&k);
            if nk.starts_with("assets/minecraft/textures/block/") && nk.ends_with(".png") {
                if nk.ends_with("_n.png") || nk.ends_with("_s.png") {
                    has_lab_pbr = true;
                } else {
                    block_texture_count += 1;
                }
            }
            size_bytes += v.len() as u64;
            normalized.insert(nk, v);
        }

        let layer = PackLayer {
            info: PackLayerInfo {
                name: name.into(),
                path: PathBuf::from("<memory>"),
                is_vanilla: !highest_priority,
                is_zip: false,
                has_lab_pbr,
                size_bytes,
                block_texture_count,
            },
            source: PackSource::InMemory {
                entries: normalized,
            },
        };
        if highest_priority {
            self.layers.insert(0, layer);
        } else {
            self.layers.push(layer);
        }
    }

    /// Metadata for all active pack layers in priority order (highest first).
    pub fn layer_infos(&self) -> Vec<PackLayerInfo> {
        self.layers.iter().map(|l| l.info.clone()).collect()
    }

    /// True if any pack in the stack provides LabPBR `_n.png` or `_s.png` companion maps.
    pub fn has_lab_pbr(&self) -> bool {
        self.layers.iter().any(|l| l.info.has_lab_pbr)
    }

    /// Returns whether any layer contains `rel_path` (e.g. `"assets/minecraft/textures/block/stone.png"`).
    pub fn contains(&self, rel_path: &str) -> bool {
        let norm = normalize_asset_path(rel_path);
        self.layers.iter().any(|layer| layer.contains(&norm))
    }

    /// Reads raw bytes for `rel_path` from the highest-priority layer that provides it.
    pub fn read_bytes(&self, rel_path: &str) -> Option<Vec<u8>> {
        let norm = normalize_asset_path(rel_path);
        for layer in &self.layers {
            if let Some(bytes) = layer.read_bytes(&norm) {
                return Some(bytes);
            }
        }
        None
    }

    /// Reads UTF-8 text for `rel_path` from the highest-priority layer that provides it.
    pub fn read_text(&self, rel_path: &str) -> Option<String> {
        let bytes = self.read_bytes(rel_path)?;
        String::from_utf8(bytes).ok()
    }

    /// Reads a texture PNG and its optional LabPBR `_n.png` (normal) and `_s.png` (specular)
    /// companion maps. Each map resolves independently through the stack so overlays work cleanly.
    pub fn read_texture_with_pbr(&self, texture_rel_path: &str) -> Option<TexturePbrBytes> {
        let norm = normalize_asset_path(texture_rel_path);
        let albedo = self.read_bytes(&norm)?;
        if !self.has_lab_pbr() {
            return Some((albedo, None, None));
        }
        let stem = norm.strip_suffix(".png").unwrap_or(&norm);
        let normal = self.read_bytes(&format!("{stem}_n.png"));
        let specular = self.read_bytes(&format!("{stem}_s.png"));
        Some((albedo, normal, specular))
    }

    /// Lists all unique relative asset paths starting with `prefix` across all layers.
    pub fn list_prefix(&self, prefix: &str) -> Vec<String> {
        let norm_prefix = normalize_asset_path(prefix);
        let mut out = HashSet::new();
        for layer in &self.layers {
            layer.collect_prefix(&norm_prefix, &mut out);
        }
        let mut sorted: Vec<String> = out.into_iter().collect();
        sorted.sort();
        sorted
    }
}

impl PackLayer {
    fn contains(&self, norm_path: &str) -> bool {
        match &self.source {
            PackSource::Zip { entries, .. } => entries.contains(norm_path),
            PackSource::Directory { root } => root.join(norm_path).is_file(),
            PackSource::InMemory { entries } => entries.contains_key(norm_path),
        }
    }

    fn read_bytes(&self, norm_path: &str) -> Option<Vec<u8>> {
        match &self.source {
            PackSource::Zip { archive, entries } => {
                if !entries.contains(norm_path) {
                    return None;
                }
                let mut guard = archive.lock().ok()?;
                let mut file = guard.by_name(norm_path).ok()?;
                let mut buf = Vec::with_capacity(file.size() as usize);
                file.read_to_end(&mut buf).ok()?;
                Some(buf)
            }
            PackSource::Directory { root } => {
                let full = root.join(norm_path);
                if !full.is_file() {
                    return None;
                }
                std::fs::read(full).ok()
            }
            PackSource::InMemory { entries } => entries.get(norm_path).cloned(),
        }
    }

    fn collect_prefix(&self, norm_prefix: &str, out: &mut HashSet<String>) {
        match &self.source {
            PackSource::Zip { entries, .. } => {
                for name in entries {
                    if name.starts_with(norm_prefix) {
                        out.insert(name.clone());
                    }
                }
            }
            PackSource::Directory { root } => {
                let start = root.join(norm_prefix);
                let walk_root = if start.is_dir() {
                    start
                } else if let Some(parent) = start.parent() {
                    if parent.is_dir() {
                        parent.to_path_buf()
                    } else {
                        return;
                    }
                } else {
                    return;
                };
                collect_dir_files(root, &walk_root, norm_prefix, out);
            }
            PackSource::InMemory { entries } => {
                for name in entries.keys() {
                    if name.starts_with(norm_prefix) {
                        out.insert(name.clone());
                    }
                }
            }
        }
    }
}

fn open_pack_layer(path: &Path, is_vanilla: bool) -> Result<PackLayer> {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown_pack")
        .to_string();

    if path.is_dir() {
        let mut has_lab_pbr = false;
        let mut block_texture_count = 0usize;
        let mut size_bytes = 0u64;
        let tex_dir = path
            .join("assets")
            .join("minecraft")
            .join("textures")
            .join("block");
        if tex_dir.is_dir() {
            scan_dir_stats(
                &tex_dir,
                &mut has_lab_pbr,
                &mut block_texture_count,
                &mut size_bytes,
            );
        }
        return Ok(PackLayer {
            info: PackLayerInfo {
                name,
                path: path.to_path_buf(),
                is_vanilla,
                is_zip: false,
                has_lab_pbr,
                size_bytes,
                block_texture_count,
            },
            source: PackSource::Directory {
                root: path.to_path_buf(),
            },
        });
    }

    let meta = std::fs::metadata(path)
        .with_context(|| format!("failed to stat asset archive {}", path.display()))?;
    let file = File::open(path)
        .with_context(|| format!("failed to open asset archive {}", path.display()))?;
    let archive = ZipArchive::new(file)
        .with_context(|| format!("failed to parse zip/jar archive {}", path.display()))?;

    let mut entries = HashSet::with_capacity(archive.len());
    let mut has_lab_pbr = false;
    let mut block_texture_count = 0usize;

    for i in 0..archive.len() {
        if let Some(raw_name) = archive.name_for_index(i) {
            if raw_name.ends_with('/') {
                continue;
            }
            let norm = normalize_asset_path(raw_name);
            if norm.starts_with("assets/minecraft/textures/block/") && norm.ends_with(".png") {
                if norm.ends_with("_n.png") || norm.ends_with("_s.png") {
                    has_lab_pbr = true;
                } else {
                    block_texture_count += 1;
                }
            }
            entries.insert(norm);
        }
    }

    Ok(PackLayer {
        info: PackLayerInfo {
            name,
            path: path.to_path_buf(),
            is_vanilla,
            is_zip: true,
            has_lab_pbr,
            size_bytes: meta.len(),
            block_texture_count,
        },
        source: PackSource::Zip {
            archive: Mutex::new(archive),
            entries,
        },
    })
}

fn scan_dir_stats(
    dir: &Path,
    has_lab_pbr: &mut bool,
    block_texture_count: &mut usize,
    size_bytes: &mut u64,
) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() {
            scan_dir_stats(&p, has_lab_pbr, block_texture_count, size_bytes);
        } else if let Some(fname) = p.file_name().and_then(|s| s.to_str()) {
            if let Ok(m) = entry.metadata() {
                *size_bytes += m.len();
            }
            if fname.ends_with(".png") {
                if fname.ends_with("_n.png") || fname.ends_with("_s.png") {
                    *has_lab_pbr = true;
                } else {
                    *block_texture_count += 1;
                }
            }
        }
    }
}

fn collect_dir_files(
    pack_root: &Path,
    cur_dir: &Path,
    norm_prefix: &str,
    out: &mut HashSet<String>,
) {
    let Ok(rd) = std::fs::read_dir(cur_dir) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_dir_files(pack_root, &p, norm_prefix, out);
        } else if let Ok(rel) = p.strip_prefix(pack_root) {
            let norm = normalize_asset_path(&rel.to_string_lossy());
            if norm.starts_with(norm_prefix) {
                out.insert(norm);
            }
        }
    }
}

/// Normalizes resource path separators and trims any leading slashes.
pub fn normalize_asset_path(path: &str) -> String {
    let replaced = path.replace('\\', "/");
    replaced.trim_start_matches('/').to_string()
}

/// Converts a Minecraft namespaced resource ID (e.g. `"minecraft:block/stone"` or `"block/stone"`)
/// into its relative texture path `"assets/<ns>/textures/<path>.png"`.
pub fn texture_id_to_asset_path(id: &str) -> String {
    let (ns, path) = split_namespace(id);
    let clean = path.strip_suffix(".png").unwrap_or(path);
    format!("assets/{ns}/textures/{clean}.png")
}

/// Converts a Minecraft model ID (e.g. `"minecraft:block/cube_all"` or `"block/stone"`)
/// into `"assets/<ns>/models/<path>.json"`.
pub fn model_id_to_asset_path(id: &str) -> String {
    let (ns, path) = split_namespace(id);
    let clean = path.strip_suffix(".json").unwrap_or(path);
    format!("assets/{ns}/models/{clean}.json")
}

/// Converts a Minecraft block name (e.g. `"minecraft:oak_stairs"` or `"oak_stairs"`)
/// into `"assets/<ns>/blockstates/<name>.json"`.
pub fn blockstate_id_to_asset_path(block_name: &str) -> String {
    let (ns, path) = split_namespace(block_name);
    format!("assets/{ns}/blockstates/{path}.json")
}

/// Splits `"minecraft:stone"` into `("minecraft", "stone")`, defaulting namespace to `"minecraft"`.
pub fn split_namespace(id: &str) -> (&str, &str) {
    match id.split_once(':') {
        Some((ns, rest)) => (ns, rest),
        None => ("minecraft", id),
    }
}
