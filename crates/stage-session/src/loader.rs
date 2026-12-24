//! Opens a project away from the UI thread.
//!
//! The worker never touches the running session. It reports clip details as soon as cameras and
//! the timeline can be edited, and hands over a complete scene at the end, so a failed load
//! leaves the previous scene exactly as it was.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, bail};
use crossbeam_channel::{Receiver, Sender, unbounded};
use glam::Vec3;
use stage_assets::{
    AssetBuildConfig, BlockRegistryVisuals, PlayerSkinBank, TextureAtlas, load_default_assets,
    load_player_skins_from_packs,
};
use stage_replay::{EntitySnapshot, LocalPlayerPov, VirtualTimelinePlayer};
use stage_types::{
    CameraTrack, ClipMarker, ClipSourceKind, FlashbackClipRef, StageProject,
    output_time_to_replay_tick,
};
use stage_world::{SavedWorld, WorldMeshManager};

use crate::session::{enabled_extra_pack_paths, mc_ticks_to_hours, recenter_cameras_around};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadPhase {
    /// Clips read so far, and how many there are.
    Clips(usize, usize),
    Assets,
    FirstFrame,
    Terrain,
}

impl LoadPhase {
    pub fn label(self) -> String {
        match self {
            Self::Clips(_, 0) => "Reading the replay".into(),
            Self::Clips(done, total) => format!("Reading replay clips {done}/{total}"),
            Self::Assets => "Loading block textures".into(),
            Self::FirstFrame => "Decoding the first frame".into(),
            Self::Terrain => "Reading saved terrain".into(),
        }
    }

    /// Only the clip count is measurable.
    pub fn fraction(self) -> Option<f32> {
        match self {
            Self::Clips(done, total) if total > 0 => Some(done as f32 / total as f32),
            _ => None,
        }
    }
}

/// What the replay files say about a project. Applied by clip id, so edits made in the meantime
/// survive.
#[derive(Debug, Clone, Default)]
pub struct ProjectDetails {
    mc_version: Option<String>,
    clips: Vec<FlashbackClipRef>,
    /// Cameras placed around the recording, for a project that has none of its own yet.
    cameras: Option<Vec<CameraTrack>>,
}

impl ProjectDetails {
    pub fn apply(&self, project: &mut StageProject) {
        if let Some(version) = &self.mc_version {
            project.mc_version.clone_from(version);
        }
        for found in &self.clips {
            let Some(clip) = project
                .clips
                .iter_mut()
                .find(|clip| clip.id == found.id && clip.path == found.path && clip.enabled)
            else {
                continue;
            };
            clip.enabled = found.enabled;
            clip.total_ticks = found.total_ticks;
            clip.markers.clone_from(&found.markers);
            clip.trim_in_ticks = found.trim_in_ticks;
            clip.trim_out_ticks = found.trim_out_ticks;
            clip.mc_version.clone_from(&found.mc_version);
            clip.data_version = found.data_version;
        }
        if let Some(cameras) = &self.cameras {
            project.camera_tracks.clone_from(cameras);
        }
    }
}

/// Block textures and models for one Minecraft version and stack of resource packs.
#[derive(Clone)]
pub struct SceneAssets {
    pub(crate) key: AssetKey,
    pub(crate) atlas: Arc<TextureAtlas>,
    pub(crate) visuals: Arc<BlockRegistryVisuals>,
    pub(crate) skins: PlayerSkinBank,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AssetKey {
    version: String,
    packs: Vec<PathBuf>,
}

impl SceneAssets {
    pub(crate) fn load(version: &str, packs: Vec<PathBuf>) -> Result<Self> {
        tracing::info!(
            "Loading Minecraft assets for {version} with {} resource pack(s)",
            packs.len()
        );
        let (atlas, visuals, stack) =
            load_default_assets(Some(version), &packs, &AssetBuildConfig::default())
                .with_context(|| format!("Failed to load Minecraft assets for {version}"))?;
        Ok(Self {
            skins: load_player_skins_from_packs(&Arc::new(stack)),
            atlas: Arc::new(atlas),
            visuals: Arc::new(visuals),
            key: AssetKey {
                version: version.to_owned(),
                packs,
            },
        })
    }

    pub(crate) fn match_project(&self, project: &StageProject) -> bool {
        self.key.version == project.mc_version
            && self.key.packs == enabled_extra_pack_paths(project)
    }

    /// Loads assets for `project`, unless `cached` already matches.
    fn for_project(
        project: &StageProject,
        version: &str,
        cached: Option<Self>,
        report: &Reporter,
    ) -> Result<Self> {
        let key = AssetKey {
            version: version.to_owned(),
            packs: enabled_extra_pack_paths(project),
        };
        match cached {
            Some(cached) if cached.key == key => Ok(cached),
            _ => {
                report.phase(LoadPhase::Assets);
                Self::load(version, key.packs)
            }
        }
    }
}

pub(crate) struct ReplayStart {
    pub player: VirtualTimelinePlayer,
    pub entities: Vec<EntitySnapshot>,
    pub local_player: Option<LocalPlayerPov>,
    pub tod_hours: f32,
    pub rain: f32,
    pub tick: u64,
}

/// A complete scene, ready to replace the one in the session.
pub struct LoadedScene {
    pub details: ProjectDetails,
    pub(crate) assets: Option<SceneAssets>,
    pub(crate) world: Option<(WorldMeshManager, Vec3)>,
    pub(crate) replay: Option<ReplayStart>,
    pub(crate) show_demo: bool,
    pub summary: String,
    /// Inputs that could not be read and were left out.
    pub problems: Vec<String>,
}

pub enum LoadEvent {
    Phase(LoadPhase),
    /// Cameras and the timeline can be edited from here on.
    Editable(ProjectDetails),
    Finished(Box<Result<LoadedScene>>),
}

struct Reporter<'a> {
    events: &'a Sender<LoadEvent>,
    cancel: &'a AtomicBool,
}

impl Reporter<'_> {
    fn phase(&self, phase: LoadPhase) {
        let _ = self.events.send(LoadEvent::Phase(phase));
    }

    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    fn check(&self) -> Result<()> {
        if self.cancelled() {
            bail!("Loading was cancelled");
        }
        Ok(())
    }
}

/// A load in progress. Dropping it cancels the work.
pub struct SceneLoad {
    events: Receiver<LoadEvent>,
    cancel: Arc<AtomicBool>,
}

impl SceneLoad {
    pub(crate) fn spawn(
        project: StageProject,
        place_cameras: bool,
        cached: Option<SceneAssets>,
    ) -> Result<Self> {
        let (send, events) = unbounded();
        let cancel = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&cancel);
        std::thread::Builder::new()
            .name("stage-project-load".into())
            .spawn(move || {
                let report = Reporter {
                    events: &send,
                    cancel: &stop,
                };
                let result = load(project, place_cameras, cached, &report);
                let _ = send.send(LoadEvent::Finished(Box::new(result)));
            })
            .context("Could not start loading the project")?;
        Ok(Self { events, cancel })
    }

    pub fn poll(&self) -> Option<LoadEvent> {
        match self.events.try_recv() {
            Ok(event) => Some(event),
            Err(crossbeam_channel::TryRecvError::Empty) => None,
            Err(crossbeam_channel::TryRecvError::Disconnected) => Some(LoadEvent::Finished(
                Box::new(Err(anyhow::anyhow!("The loader stopped unexpectedly"))),
            )),
        }
    }
}

impl Drop for SceneLoad {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

fn missing(what: &str, path: &Path) -> String {
    format!("{what} not found: {}", path.display())
}

fn load(
    mut project: StageProject,
    place_cameras: bool,
    cached: Option<SceneAssets>,
    report: &Reporter,
) -> Result<LoadedScene> {
    let mut problems: Vec<String> = project
        .resource_packs
        .iter()
        .filter(|pack| pack.enabled && !pack.is_vanilla)
        .map(|pack| Path::new(&pack.filename))
        // Packs are added with their full path. Bare names are samples from the demo project.
        .filter(|path| path.is_absolute() && !path.exists())
        .map(|path| missing("Resource pack", path))
        .collect();
    let real = |clip: &FlashbackClipRef| clip.enabled && clip.source_kind != ClipSourceKind::Demo;
    let has_replay = project.clips.iter().any(real);

    let mut player = None;
    let mut details = ProjectDetails::default();
    if has_replay {
        report.phase(LoadPhase::Clips(0, 0));
        let opened = VirtualTimelinePlayer::from_clip_refs_with(&project.clips, |done, total| {
            report.phase(LoadPhase::Clips(done, total));
            !report.cancelled()
        });
        report.check()?;
        let opened = opened.context("The replay could not be opened")?;
        read_details(&mut project, &opened, &mut problems);
        details.mc_version = Some(project.mc_version.clone());
        details.clips.clone_from(&project.clips);
        player = Some(opened);
    }
    let saved = match project.saved_world.as_deref() {
        // The replay carries its own chunks, so it is still worth opening without the terrain.
        Some(path) if player.is_some() => SavedWorld::open(path)
            .inspect_err(|error| {
                problems.push(format!(
                    "Saved terrain could not be read: {} ({error:#})",
                    path.display()
                ));
            })
            .ok(),
        Some(path) => Some(SavedWorld::open(path)?),
        None => None,
    };
    if let (None, Some(saved)) = (&player, &saved) {
        project.mc_version.clone_from(&saved.version);
        details.mc_version = Some(saved.version.clone());
    }
    // New cameras need to know where the recording is, which takes the first frame.
    if !place_cameras {
        let _ = report.events.send(LoadEvent::Editable(details.clone()));
    }

    if player.is_none() && saved.is_none() {
        let show_demo = project.clips.iter().any(|clip| clip.enabled);
        if place_cameras {
            let _ = report.events.send(LoadEvent::Editable(details.clone()));
        }
        return Ok(LoadedScene {
            details,
            assets: None,
            world: None,
            replay: None,
            show_demo,
            summary: if show_demo {
                "Loaded the demo scene".into()
            } else {
                "The timeline has no enabled clips".into()
            },
            problems,
        });
    }

    let version = project.mc_version.clone();
    let assets = SceneAssets::for_project(&project, &version, cached, report)?;
    report.check()?;
    let mut world =
        WorldMeshManager::new(Arc::clone(&assets.visuals), project.preview.world.clone());
    let saved_spawn = saved.as_ref().map(|saved| saved.spawn);
    if let Some(saved) = saved {
        world.attach_saved_world(saved, &version);
    }

    let (anchor, replay, summary) = if let Some(mut player) = player {
        report.phase(LoadPhase::FirstFrame);
        let tick = output_time_to_replay_tick(
            project.timeline.playhead_secs,
            &project.timeline,
            player.total_ticks(),
        )
        .floor() as u64;
        let mut delta = player
            .seek_to_tick(tick)
            .context("The first replay frame could not be decoded")?;
        world.take_frame_delta(&mut delta);
        let anchor = delta
            .local_player
            .map(|player| player.position.as_vec3())
            .or_else(|| world.store().world_center())
            .or_else(|| world.saved_spawn())
            .unwrap_or(Vec3::new(0.0, 68.0, 0.0));
        let summary = format!(
            "Loaded {} clip(s) · Minecraft {version}",
            player.clip_count()
        );
        let start = ReplayStart {
            player,
            entities: delta.entities,
            local_player: delta.local_player,
            tod_hours: mc_ticks_to_hours(delta.time_of_day_ticks),
            rain: delta.rain_level,
            tick,
        };
        (anchor, Some(start), summary)
    } else {
        report.phase(LoadPhase::Terrain);
        let spawn = saved_spawn.unwrap_or_default();
        world.load_saved_world_sync(spawn, 12, || report.cancelled());
        report.check()?;
        let anchor = saved_world_anchor(&world, spawn)?;
        (
            anchor,
            None,
            format!("Opened the world · Minecraft {version}"),
        )
    };
    report.check()?;

    if place_cameras {
        recenter_cameras_around(&mut project, anchor);
        details.cameras = Some(project.camera_tracks);
        let _ = report.events.send(LoadEvent::Editable(details.clone()));
    }
    tracing::info!("{summary} around {anchor:.1}");
    Ok(LoadedScene {
        details,
        assets: Some(assets),
        world: Some((world, anchor)),
        replay,
        show_demo: false,
        summary,
        problems,
    })
}

/// Copies what the archives say into `project`, and turns off clips that could not be read.
fn read_details(
    project: &mut StageProject,
    player: &VirtualTimelinePlayer,
    problems: &mut Vec<String>,
) {
    // Unreadable clips are skipped while later clips still load, so match by project slot.
    let mut accepted = player.clips().iter().peekable();
    for (index, clip) in project.clips.iter_mut().enumerate() {
        if !clip.enabled || clip.source_kind == ClipSourceKind::Demo {
            continue;
        }
        let Some(opened) = accepted.next_if(|opened| opened.source_ref_idx == Some(index)) else {
            clip.enabled = false;
            problems.push(if Path::new(&clip.path).exists() {
                format!("Clip could not be read: {}", clip.name)
            } else {
                missing("Clip", Path::new(&clip.path))
            });
            continue;
        };
        let meta = opened.archive.metadata();
        clip.total_ticks = opened.archive.total_ticks().max(1);
        clip.markers = (meta.markers.iter())
            .map(|marker| ClipMarker {
                tick: marker.tick,
                label: marker.description.clone(),
                color: [16, 8, 0].map(|shift| (marker.colour >> shift) as u8),
            })
            .collect();
        clip.trim_in_ticks = opened.trim_in_ticks;
        clip.trim_out_ticks = opened.trim_out_ticks.max(1);
        if !meta.version_string.is_empty() {
            clip.mc_version.clone_from(&meta.version_string);
            project.mc_version.clone_from(&meta.version_string);
        }
        if meta.data_version > 0 {
            clip.data_version = meta.data_version as u32;
        }
    }
}

fn saved_world_anchor(world: &WorldMeshManager, spawn: Vec3) -> Result<Vec3> {
    if world.store().chunk_count() == 0 {
        if let Some(error) = world.saved_last_error() {
            bail!(
                "No terrain could be read from this world ({} chunks failed, first error: {error})",
                world.saved_failed_chunks()
            );
        }
        bail!(
            "This world has no saved terrain near ({:.0}, {:.0}, {:.0})",
            spawn.x,
            spawn.y,
            spawn.z
        );
    }
    Ok(world.store().world_bounds().map_or(spawn, |(min, max)| {
        Vec3::new(
            (min[0] + max[0]) as f32 * 0.5,
            min[1] as f32 * 0.25 + max[1] as f32 * 0.75,
            (min[2] + max[2]) as f32 * 0.5,
        )
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn finish(load: &SceneLoad) -> (Vec<LoadPhase>, Option<ProjectDetails>, Result<LoadedScene>) {
        let (mut phases, mut editable) = (Vec::new(), None);
        let start = std::time::Instant::now();
        loop {
            match load.poll() {
                Some(LoadEvent::Phase(phase)) => phases.push(phase),
                Some(LoadEvent::Editable(details)) => editable = Some(details),
                Some(LoadEvent::Finished(result)) => return (phases, editable, *result),
                None => std::thread::sleep(std::time::Duration::from_millis(2)),
            }
            assert!(start.elapsed().as_secs() < 20, "loading hangs");
        }
    }

    fn broken_project() -> StageProject {
        let mut project = StageProject::demo_citadel();
        for clip in &mut project.clips {
            clip.source_kind = ClipSourceKind::FlashbackZip;
            clip.path = format!("does-not-exist/{}.zip", clip.id);
        }
        project
    }

    #[test]
    fn a_project_without_readable_clips_fails_before_it_becomes_editable() {
        let load = SceneLoad::spawn(broken_project(), false, None).unwrap();
        let (_, editable, result) = finish(&load);
        assert!(editable.is_none(), "the previous project must stay active");
        assert!(result.is_err());
    }

    #[test]
    fn the_demo_scene_loads_and_is_editable() {
        let load = SceneLoad::spawn(StageProject::demo_citadel(), false, None).unwrap();
        let (_, editable, result) = finish(&load);
        assert!(editable.is_some());
        let scene = result.unwrap();
        assert!(scene.show_demo && scene.problems.is_empty());
    }

    #[test]
    fn details_keep_edits_that_were_made_while_loading() {
        let mut project = StageProject::demo_citadel();
        let mut found = project.clips.clone();
        found[0].total_ticks = 777;
        found[1].total_ticks = 888;
        let details = ProjectDetails {
            mc_version: Some("26.3".into()),
            clips: found,
            cameras: None,
        };
        project.camera_tracks[0].name = "Renamed meanwhile".into();
        project.clips.remove(1);
        project.clips.swap(0, 1);
        details.apply(&mut project);
        assert_eq!(project.camera_tracks[0].name, "Renamed meanwhile");
        assert_eq!(project.clips.len(), 3);
        assert_eq!(project.clips[1].total_ticks, 777);
        assert_eq!(project.mc_version, "26.3");
    }
}
