//! Items as small models: pixel pictures with thin edges, or the model of a block.

use std::sync::Arc;

use hashbrown::HashMap;
use image::{RgbaImage, imageops};
use serde_json::Value;
use stage_types::shape::{ShapeFace, TexturedShape};

use crate::atlas::decode_first_frame_rgba;
use crate::models::{
    FaceDir, ModelTexture, RawModelElement, RawModelJson, apply_element_rotation, classify_tint,
    default_face_uv, make_box_face_positions, resolve_texture_var,
};
use crate::packs::{
    AssetPackStack, model_id_to_asset_path, split_namespace, texture_id_to_asset_path,
};
use crate::skins::SKIN_SIZE;

/// Pictures larger than this get no edges, since each pixel would need its own.
const MAX_EDGED_SIZE: u32 = 32;
const LAYERS: usize = 8;

type Tint = Option<[u8; 3]>;

/// Pictures that a shape needs, by key.
pub(crate) type Pictures = Vec<(Arc<str>, Vec<u8>)>;

/// What `assets/minecraft/items/*.json` picks for an item that just lies there.
struct Definition {
    model: String,
    tints: Vec<Tint>,
    /// Drawn by code in the game, such as chests and beds.
    special: bool,
}

struct Model {
    textures: HashMap<String, ModelTexture>,
    elements: Vec<RawModelElement>,
}

/// Reads an item by its name without `minecraft:`.
pub(crate) fn item_shape(packs: &AssetPackStack, name: &str) -> Option<(TexturedShape, Pictures)> {
    let definition = definition(packs, name);
    let model = load_model(packs, &definition.model, 0)?;
    let tint = |index: i32| {
        let index = usize::try_from(index).ok()?;
        definition.tints.get(index).copied().flatten().or_else(|| {
            let [r, g, b] = classify_tint(name, &[]).default_rgb();
            (index == 0 && [r, g, b] != [255; 3]).then_some([r, g, b])
        })
    };
    if let Some(flat) = flat_shape(packs, name, &model, &tint) {
        return Some(flat);
    }
    if definition.special || model.elements.is_empty() {
        return Some(plain_box(packs, &model)?);
    }
    block_shape(packs, &model, &tint)
}

/// Reads a model as it is, for example `block/item_frame`.
pub(crate) fn model_shape(
    packs: &AssetPackStack,
    model: &str,
) -> Option<(TexturedShape, Pictures)> {
    block_shape(packs, &load_model(packs, model, 0)?, &|_| None)
}

fn definition(packs: &AssetPackStack, name: &str) -> Definition {
    let read = || {
        let text = packs.read_text(&format!("assets/minecraft/items/{name}.json"))?;
        let json: Value = serde_json::from_str(&text).ok()?;
        resting_model(json.get("model")?)
    };
    // Before 1.21.4 an item had the model of the same name.
    read().unwrap_or_else(|| Definition {
        model: format!("item/{name}"),
        tints: Vec::new(),
        special: false,
    })
}

fn resting_model(model: &Value) -> Option<Definition> {
    let kind = model.get("type")?.as_str()?;
    match split_namespace(kind).1 {
        "model" => Some(Definition {
            model: model.get("model")?.as_str()?.to_owned(),
            tints: model
                .get("tints")
                .and_then(Value::as_array)
                .map(|tints| tints.iter().map(constant_tint).collect())
                .unwrap_or_default(),
            special: false,
        }),
        "special" => Some(Definition {
            model: model.get("base")?.as_str()?.to_owned(),
            tints: Vec::new(),
            special: true,
        }),
        "composite" => resting_model(model.get("models")?.get(0)?),
        "condition" => resting_model(model.get("on_false")?),
        "select" | "range_dispatch" => {
            model.get("fallback").and_then(resting_model).or_else(|| {
                let cases = model.get("cases").or_else(|| model.get("entries"))?;
                resting_model(cases.get(0)?.get("model")?)
            })
        }
        _ => None,
    }
}

fn constant_tint(tint: &Value) -> Tint {
    let value = tint.get("value").or_else(|| tint.get("default"))?;
    let rgb = value.as_i64()? as u32;
    let rgb = [(rgb >> 16) as u8, (rgb >> 8) as u8, rgb as u8];
    (rgb != [255; 3]).then_some(rgb)
}

fn load_model(packs: &AssetPackStack, id: &str, depth: u8) -> Option<Model> {
    if depth > 16 {
        return None;
    }
    let text = packs.read_text(&model_id_to_asset_path(id))?;
    let raw: RawModelJson = serde_json::from_str(&text).ok()?;
    let mut model = raw
        .parent
        .and_then(|parent| load_model(packs, &parent, depth + 1))
        .unwrap_or_else(|| Model {
            textures: HashMap::new(),
            elements: Vec::new(),
        });
    model.textures.extend(raw.textures);
    if let Some(elements) = raw.elements {
        model.elements = elements;
    }
    Some(model)
}

fn read_texture(packs: &AssetPackStack, id: &str) -> Option<RgbaImage> {
    decode_first_frame_rgba(&packs.read_bytes(&texture_id_to_asset_path(id))?)
}

fn colored(mut image: RgbaImage, tint: Tint) -> RgbaImage {
    if let Some(tint) = tint {
        for pixel in image.pixels_mut() {
            for (value, factor) in pixel.0.iter_mut().zip(tint) {
                *value = (u16::from(*value) * u16::from(factor) / 255) as u8;
            }
        }
    }
    image
}

/// All pictures share the size of player skins.
fn skin_sized(image: &RgbaImage) -> Vec<u8> {
    let filter = if image.width() > SKIN_SIZE {
        imageops::FilterType::Triangle
    } else {
        imageops::FilterType::Nearest
    };
    imageops::resize(image, SKIN_SIZE, SKIN_SIZE, filter).into_raw()
}

fn flat_shape(
    packs: &AssetPackStack,
    name: &str,
    model: &Model,
    tint: &dyn Fn(i32) -> Tint,
) -> Option<(TexturedShape, Pictures)> {
    let mut picture: Option<RgbaImage> = None;
    for index in 0..LAYERS {
        let variable = format!("#layer{index}");
        let Some((id, _)) = resolve_texture_var(&variable, &model.textures) else {
            break;
        };
        let layer = colored(read_texture(packs, id)?, tint(index as i32));
        match &mut picture {
            Some(below) => {
                let layer = if layer.dimensions() == below.dimensions() {
                    layer
                } else {
                    let (width, height) = below.dimensions();
                    imageops::resize(&layer, width, height, imageops::FilterType::Nearest)
                };
                imageops::overlay(below, &layer, 0, 0);
            }
            None => picture = Some(layer),
        }
    }
    let picture = picture?;
    let key: Arc<str> = format!("item/{name}").into();
    let faces = picture_faces(&picture, &key);
    let shape = TexturedShape { faces, flat: true };
    Some((shape, vec![(key, skin_sized(&picture))]))
}

/// The picture on both sides, a sixteenth of a block apart, and the edges between them.
fn picture_faces(picture: &RgbaImage, key: &Arc<str>) -> Vec<ShapeFace> {
    const BACK: f32 = 7.5 / 16.0;
    const FRONT: f32 = 8.5 / 16.0;
    let face = |corners, uvs| ShapeFace {
        corners,
        uvs,
        texture: Arc::clone(key),
    };
    let whole = [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]];
    let mut faces = vec![
        face(
            make_box_face_positions([0.0, 0.0, BACK], [1.0, 1.0, FRONT], FaceDir::South),
            whole,
        ),
        face(
            make_box_face_positions([0.0, 0.0, BACK], [1.0, 1.0, FRONT], FaceDir::North),
            whole.map(|[u, v]| [1.0 - u, v]),
        ),
    ];
    let (width, height) = picture.dimensions();
    if width.max(height) > MAX_EDGED_SIZE {
        return faces;
    }
    let solid = |x: i64, y: i64| {
        (0..i64::from(width)).contains(&x)
            && (0..i64::from(height)).contains(&y)
            && picture.get_pixel(x as u32, y as u32).0[3] >= 32
    };
    let (step_x, step_y) = (1.0 / width as f32, 1.0 / height as f32);
    for (x, y) in (0..height).flat_map(|y| (0..width).map(move |x| (x, y))) {
        let (column, row) = (i64::from(x), i64::from(y));
        if !solid(column, row) {
            continue;
        }
        let (left, top) = (x as f32 * step_x, 1.0 - y as f32 * step_y);
        let min = [left, top - step_y, BACK];
        let max = [left + step_x, top, FRONT];
        let middle = [(x as f32 + 0.5) * step_x, (y as f32 + 0.5) * step_y];
        for (dir, [dx, dy]) in [
            (FaceDir::Up, [0, -1]),
            (FaceDir::Down, [0, 1]),
            (FaceDir::West, [-1, 0]),
            (FaceDir::East, [1, 0]),
        ] {
            if !solid(column + dx, row + dy) {
                faces.push(face(make_box_face_positions(min, max, dir), [middle; 4]));
            }
        }
    }
    faces
}

fn block_shape(
    packs: &AssetPackStack,
    model: &Model,
    tint: &dyn Fn(i32) -> Tint,
) -> Option<(TexturedShape, Pictures)> {
    let mut pictures = Pictures::new();
    let mut faces = Vec::new();
    for element in &model.elements {
        let (min, max) = (element.from.map(|v| v / 16.0), element.to.map(|v| v / 16.0));
        for (side, face) in &element.faces {
            let Some(dir) = FaceDir::from_mc_name(side) else {
                continue;
            };
            let Some((id, _)) = resolve_texture_var(&face.texture, &model.textures) else {
                continue;
            };
            let tint = tint(face.tintindex);
            let key = match tint {
                Some([r, g, b]) => format!("{id}#{r:02x}{g:02x}{b:02x}"),
                None => id.to_owned(),
            };
            let texture = match pictures.iter().find(|(known, _)| **known == *key) {
                Some((known, _)) => Arc::clone(known),
                None => {
                    let Some(image) = read_texture(packs, id) else {
                        continue;
                    };
                    let key: Arc<str> = key.into();
                    pictures.push((Arc::clone(&key), skin_sized(&colored(image, tint))));
                    key
                }
            };
            let [u0, v0, u1, v1] = face
                .uv
                .unwrap_or_else(|| default_face_uv(element.from, element.to, dir))
                .map(|v| v / 16.0);
            let mut uvs = [[u0, v0], [u0, v1], [u1, v1], [u1, v0]];
            uvs.rotate_right((face.rotation.rem_euclid(360) / 90) as usize);
            let mut corners = make_box_face_positions(min, max, dir);
            if let Some(rotation) = &element.rotation {
                corners = corners.map(|corner| apply_element_rotation(corner, rotation));
            }
            faces.push(ShapeFace {
                corners,
                uvs,
                texture,
            });
        }
    }
    (!faces.is_empty()).then_some((TexturedShape { faces, flat: false }, pictures))
}

/// Stands in for models that the game draws with code.
fn plain_box(packs: &AssetPackStack, model: &Model) -> Option<(TexturedShape, Pictures)> {
    let (id, _) = resolve_texture_var("#particle", &model.textures)?;
    let key: Arc<str> = id.into();
    let picture = skin_sized(&read_texture(packs, id)?);
    let faces = FaceDir::ALL.map(|dir| ShapeFace {
        corners: make_box_face_positions([1.0 / 16.0; 3], [15.0 / 16.0; 3], dir),
        uvs: [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]],
        texture: Arc::clone(&key),
    });
    let shape = TexturedShape {
        faces: faces.into(),
        flat: false,
    };
    Some((shape, vec![(key, picture)]))
}

#[cfg(test)]
mod tests {
    use image::Rgba;

    use super::*;

    fn png(size: u32, pixel: impl Fn(u32, u32) -> Rgba<u8>) -> Vec<u8> {
        let mut bytes = Vec::new();
        RgbaImage::from_fn(size, size, pixel)
            .write_to(
                &mut std::io::Cursor::new(&mut bytes),
                image::ImageFormat::Png,
            )
            .unwrap();
        bytes
    }

    fn packs(files: &[(&str, &[u8])]) -> AssetPackStack {
        let mut packs = AssetPackStack::new();
        let files = files
            .iter()
            .map(|(path, bytes)| (format!("assets/minecraft/{path}"), bytes.to_vec()));
        packs.push_memory_layer("test", files.collect(), false);
        packs
    }

    #[test]
    fn pictures_get_edges_where_they_end() {
        // Two opaque pixels side by side.
        let picture = png(4, |x, y| {
            Rgba([
                200,
                100,
                50,
                if y == 1 && (x == 1 || x == 2) { 255 } else { 0 },
            ])
        });
        let packs = packs(&[
            ("items/thing.json", br#"{"model":{"type":"minecraft:condition","on_true":{},"on_false":{"type":"minecraft:model","model":"minecraft:item/thing","tints":[{"type":"minecraft:constant","value":-16711936}]}}}"#),
            ("models/item/thing.json", br#"{"parent":"item/generated","textures":{"layer0":"item/thing"}}"#),
            ("textures/item/thing.png", &picture),
        ]);
        let (shape, pictures) = item_shape(&packs, "thing").unwrap();
        assert!(shape.flat);
        assert_eq!(shape.faces.len(), 2 + 6);
        assert_eq!(pictures.len(), 1);
        // 0xff00ff00 leaves only green.
        let at = ((16 + 4) * 64 + 16 + 4) * 4;
        assert_eq!(pictures[0].1[at..at + 4], [0, 100, 0, 255]);
        assert!(item_shape(&packs, "missing").is_none());
    }

    #[test]
    fn blocks_keep_their_model_and_chests_become_a_box() {
        let picture = png(16, |_, _| Rgba([9, 9, 9, 255]));
        let packs = packs(&[
            ("models/item/slab.json", br#"{"parent":"minecraft:block/slab"}"#),
            ("models/block/slab.json", br##"{"textures":{"all":"block/stone"},"elements":[{"from":[0,0,0],"to":[16,8,16],"faces":{"up":{"texture":"#all"},"north":{"texture":"#all"}}}]}"##),
            ("items/chest.json", br#"{"model":{"type":"minecraft:special","base":"minecraft:item/chest","model":{}}}"#),
            ("models/item/chest.json", br#"{"textures":{"particle":"block/stone"}}"#),
            ("textures/block/stone.png", &picture),
        ]);
        let (slab, pictures) = item_shape(&packs, "slab").unwrap();
        assert_eq!((slab.flat, slab.faces.len(), pictures.len()), (false, 2, 1));
        let highest = slab
            .faces
            .iter()
            .flat_map(|face| face.corners)
            .map(|c| c[1]);
        assert_eq!(highest.fold(0.0, f32::max), 0.5);
        assert_eq!(item_shape(&packs, "chest").unwrap().0.faces.len(), 6);
    }

    /// Needs Minecraft: `cargo test -p stage-assets real_items -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn real_items_have_models() {
        for version in ["26.3", "26.1.1", "1.21.4", "1.21.1"] {
            let Some(jar) = crate::find_best_vanilla_jar(Some(version)) else {
                continue;
            };
            let mut packs = AssetPackStack::new();
            packs.push_vanilla_jar(&jar.path).unwrap();
            let list = format!("../../data/mc_{}_items.txt", version.replace('.', "_"));
            let names = std::fs::read_to_string(list).unwrap();
            let missing: Vec<&str> = names
                .lines()
                .filter(|name| *name != "air" && item_shape(&packs, name).is_none())
                .collect();
            println!(
                "{version}: {} items, without a model: {missing:?}",
                names.lines().count()
            );
            assert!(missing.len() < 12);
            assert!(model_shape(&packs, "block/item_frame").is_some());
        }
    }
}
