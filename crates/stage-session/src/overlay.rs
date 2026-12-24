//! Titles and names as text over the rendered picture.

use std::collections::HashMap;
use std::sync::Arc;

use glam::Vec3;
use stage_assets::{AssetPackStack, PlayerSkinBank, TextBlock, TextPainter};
use stage_render::{EntityRenderInstance, EntityVisualKind, RenderFrameParams};
use stage_types::{CameraPose, OverlayPicture, SceneVisibility, StageProject, TitleFont};
use stage_world::WorldMeshManager;

/// A line of a name is this many blocks high, as in the game.
const NAME_HEIGHT: f32 = 0.225;
/// Smaller names cannot be read.
const SMALLEST_NAME: f32 = 4.0;

/// The picture that text goes on, in pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Canvas {
    pub size: (u32, u32),
    /// The part that an export shows, as x, y, width and height. Titles are placed within it.
    pub export: [f32; 4],
}

impl Canvas {
    pub fn whole(width: u32, height: u32) -> Self {
        Self {
            size: (width, height),
            export: [0.0, 0.0, width as f32, height as f32],
        }
    }
}

/// Remembers the font and the last picture.
#[derive(Default)]
pub struct OverlayPainter {
    painter: Option<(Option<Arc<AssetPackStack>>, TextPainter)>,
    /// How much of a name was in sight, for frames in which the world is busy.
    sight: HashMap<i32, f32>,
}

impl OverlayPainter {
    /// Draws what is visible at `time`. `world` is missing while somebody else changes it.
    pub fn draw(
        &mut self,
        project: &StageProject,
        time: f64,
        frame: &RenderFrameParams,
        canvas: Canvas,
        world: Option<&WorldMeshManager>,
        pictures: &PlayerSkinBank,
    ) -> Option<Arc<OverlayPicture>> {
        let mut names = name_tags(project.visibility, frame, canvas.size);
        if let Some(world) = world {
            let from = frame.camera.position;
            let right = frame.camera.right();
            self.sight.clear();
            for name in &names {
                let ends = right * name.half_width;
                let free = [-ends, Vec3::ZERO, ends]
                    .iter()
                    .filter(|offset| world.is_in_sight(from, name.place + **offset))
                    .count();
                self.sight.insert(name.entity, free as f32 / 3.0);
            }
        }
        for name in &mut names {
            name.block.opacity *= self.sight.get(&name.entity).copied().unwrap_or(1.0);
        }
        let mut blocks: Vec<TextBlock> = names
            .into_iter()
            .map(|name| name.block)
            .filter(|block| block.opacity > 0.0)
            .collect();
        blocks.extend(titles(project, time, canvas.export));
        if blocks.is_empty() && self.painter.is_none() {
            return None;
        }

        let packs = pictures.packs();
        let known = |(known, _): &(Option<Arc<AssetPackStack>>, _)| match (known, packs) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        if !self.painter.as_ref().is_some_and(known) {
            let painter = TextPainter::new(packs.map(|packs| &**packs));
            self.painter = Some((packs.cloned(), painter));
        }
        let (_, painter) = self.painter.as_mut()?;
        painter.draw(canvas.size, blocks)
    }
}

fn titles(
    project: &StageProject,
    time: f64,
    [left, top, width, height]: [f32; 4],
) -> impl Iterator<Item = TextBlock> {
    project.titles.iter().filter_map(move |title| {
        let opacity = title.opacity(time);
        (opacity > 0.0).then(|| TextBlock {
            text: title.text.clone(),
            center: [left + title.x * width, top + title.y * height],
            line_height: title.size * height,
            color: title.color,
            opacity,
            font: title.font,
            font_file: title.font_file.clone(),
            shadow: title.shadow,
            plate: false,
        })
    })
}

struct NameTag {
    entity: i32,
    place: Vec3,
    /// About how far the name reaches to either side, in blocks.
    half_width: f32,
    distance: f32,
    block: TextBlock,
}

/// Names in front of the camera, the furthest first.
fn name_tags(
    visibility: SceneVisibility,
    frame: &RenderFrameParams,
    (width, height): (u32, u32),
) -> Vec<NameTag> {
    if !visibility.player_names && !visibility.mob_names {
        return Vec::new();
    }
    let camera = &frame.camera;
    let view = camera.view_matrix();
    let (width, height) = (width as f32, height as f32);
    let mut names: Vec<NameTag> = frame
        .entities
        .iter()
        .filter_map(|entity| {
            let wanted = match entity.kind {
                EntityVisualKind::Player if !entity.is_mob => visibility.player_names,
                _ => entity.is_mob && visibility.mob_names,
            };
            let name = without_codes(entity.username.as_deref().filter(|_| wanted)?);
            if name.is_empty() {
                return None;
            }
            let place = Vec3::from(entity.position) + Vec3::Y * name_height(entity);
            let seen = view.transform_point3(place);
            let distance = -seen.z;
            // The player who holds the camera has no name in front of it.
            if distance < 0.6 || distance > visibility.name_distance {
                return None;
            }
            let per_block = match frame.orthographic_height {
                Some(blocks) => height / blocks.max(0.01),
                None => {
                    let fov = camera_fov(camera).to_radians();
                    height * 0.5 / (fov * 0.5).tan() / distance
                }
            };
            let line_height = NAME_HEIGHT * per_block;
            if line_height < SMALLEST_NAME {
                return None;
            }
            let half_width = name.chars().count() as f32 * 0.0675;
            Some(NameTag {
                entity: entity.id,
                place,
                half_width,
                distance,
                block: TextBlock {
                    text: name,
                    center: [
                        width * 0.5 + seen.x * per_block,
                        height * 0.5 - seen.y * per_block,
                    ],
                    line_height,
                    color: [255; 3],
                    // Names vanish over the last tenth of the distance instead of at once.
                    opacity: ((visibility.name_distance - distance)
                        / (visibility.name_distance * 0.1).max(0.1))
                    .min(1.0),
                    font: TitleFont::Minecraft,
                    font_file: None,
                    shadow: false,
                    plate: true,
                },
            })
        })
        .collect();
    names.sort_by(|a, b| b.distance.total_cmp(&a.distance));
    names
}

/// The limits of the renderer's projection.
fn camera_fov(camera: &CameraPose) -> f32 {
    camera.fov_deg.clamp(15.0, 130.0)
}

/// How far above its feet the middle of an entity's name is.
fn name_height(entity: &EntityRenderInstance) -> f32 {
    let body = match entity.kind {
        EntityVisualKind::Player if entity.sneaking => 1.5,
        EntityVisualKind::Player => 1.8,
        EntityVisualKind::Creeper => 1.7,
        EntityVisualKind::Quadruped => 1.4,
        EntityVisualKind::GenericBox => 0.9,
        _ => 1.95,
    };
    body * entity.scale + 0.39
}

/// Leaves out the color codes that servers put into names.
fn without_codes(name: &str) -> String {
    let mut letters = name.chars();
    let mut plain = String::new();
    while let Some(letter) = letters.next() {
        if letter == '§' {
            letters.next();
        } else {
            plain.push(letter);
        }
    }
    plain.trim().to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn player(position: [f32; 3], name: &str) -> EntityRenderInstance {
        EntityRenderInstance {
            id: position[2] as i32,
            kind: EntityVisualKind::Player,
            position,
            username: Some(name.into()),
            ..Default::default()
        }
    }

    #[test]
    fn names_are_above_the_players_that_the_camera_sees() {
        let frame = RenderFrameParams {
            camera: CameraPose {
                position: Vec3::new(0.0, 2.19, 0.0),
                yaw_deg: 0.0,
                pitch_deg: 0.0,
                roll_deg: 0.0,
                fov_deg: 90.0,
            },
            entities: vec![
                player([0.0, 0.0, -10.0], "§aNear"),
                player([5.0, 0.0, -20.0], "Right"),
                player([0.0, 0.0, 10.0], "Behind"),
                player([0.0, 0.0, -80.0], "Far"),
            ],
            ..Default::default()
        };
        let mut visibility = SceneVisibility::default();
        assert!(name_tags(visibility, &frame, (1000, 1000)).is_empty());
        visibility.player_names = true;
        let names = name_tags(visibility, &frame, (1000, 1000));
        let texts: Vec<&str> = names.iter().map(|name| &*name.block.text).collect();
        assert_eq!(texts, ["Right", "Near"]);
        let [right, near] = [&names[0].block, &names[1].block];
        let close = |a: f32, b: f32| (a - b).abs() < 0.1;
        assert!(close(near.center[0], 500.0) && close(near.center[1], 500.0));
        assert!(close(right.center[0], 625.0) && close(right.center[1], 500.0));
        assert!(close(near.line_height, 11.25));
    }
}
