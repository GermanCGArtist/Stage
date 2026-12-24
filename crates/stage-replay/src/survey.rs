//! Reads whole recordings quickly to find out where players went and when something happened.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use glam::{DVec3, Vec3};
use hashbrown::HashMap;
use rayon::prelude::*;
use stage_types::{
    ClipActivity, ClipPath, ClipSourceKind, FlashbackClipRef, Moment, PathPoint, PlayerPath,
};
use tracing::warn;

use crate::archive::ParsedSegment;
use crate::protocol::{
    BinReader, DecodedFlashbackAction, DecodedPlayPacket, ProtocolTable, decode_flashback_action,
};
use crate::stitcher::VirtualClip;
use crate::types::{EntityEvent, Result};

/// Block changes further away from every player than this are not their work.
const REACH: f64 = 8.0;
/// Recordings that are unpacked at the same time.
const TOGETHER: usize = 4;
/// The path of a player has at most this many points in one project.
const MAX_POINTS: usize = 20_000;

/// Where one player was in the recordings of a project.
#[derive(Debug, Clone, PartialEq)]
pub struct PlayerTrail {
    pub name: String,
    /// The player whose view was recorded, in at least one clip.
    pub is_recorder: bool,
    pub path: PlayerPath,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Survey {
    /// Players that are there the longest come first.
    pub players: Vec<PlayerTrail>,
    pub activity: Vec<ClipActivity>,
}

/// How far a survey is. Can be shared with another thread, which can also stop it.
#[derive(Debug, Default)]
pub struct SurveyProgress {
    pub done: AtomicUsize,
    pub total: AtomicUsize,
    pub cancelled: AtomicBool,
}

impl Survey {
    /// Reads all enabled clips. Unreadable ones are left out. Returns `None` after a
    /// cancellation.
    pub fn read(clips: &[FlashbackClipRef], progress: &SurveyProgress) -> Option<Self> {
        let clips: Vec<_> = clips
            .iter()
            .filter(|clip| clip.enabled && clip.source_kind != ClipSourceKind::Demo)
            .collect();
        progress.total.store(clips.len(), Ordering::Relaxed);
        let mut read = Vec::with_capacity(clips.len());
        for group in clips.chunks(TOGETHER) {
            let group: Vec<_> = group
                .par_iter()
                .map(|clip| {
                    let result = read_clip(clip, &progress.cancelled);
                    progress.done.fetch_add(1, Ordering::Relaxed);
                    (clip.id.clone(), result)
                })
                .collect();
            if progress.cancelled.load(Ordering::Relaxed) {
                return None;
            }
            for (id, result) in group {
                match result {
                    Ok(clip) => read.push((id, clip)),
                    Err(error) => {
                        warn!("Could not survey clip {id}: {error}");
                        read.push((id, ClipSurvey::default()));
                    }
                }
            }
        }
        Some(Self::merge(read))
    }

    fn merge(clips: Vec<(String, ClipSurvey)>) -> Self {
        let mut survey = Self::default();
        let mut trails: Vec<(String, bool, usize, Vec<ClipPath>)> = Vec::new();
        for (id, clip) in clips {
            for player in clip.players {
                let index = trails
                    .iter()
                    .position(|(name, ..)| *name == player.name)
                    .unwrap_or_else(|| {
                        trails.push((player.name.clone(), false, 0, Vec::new()));
                        trails.len() - 1
                    });
                let trail = &mut trails[index];
                trail.1 |= player.is_recorder;
                trail.2 += player.ticks;
                trail.3.push(ClipPath {
                    clip: id.clone(),
                    points: player.points,
                });
            }
            survey.activity.push(ClipActivity {
                clip: id,
                seconds: clip.seconds,
            });
        }
        // Also tells which clips were read without finding the player.
        for (.., path) in &mut trails {
            for clip in &survey.activity {
                if !path.iter().any(|known| known.clip == clip.clip) {
                    path.push(ClipPath {
                        clip: clip.clip.clone(),
                        points: Vec::new(),
                    });
                }
            }
        }
        trails.sort_by_key(|trail| std::cmp::Reverse(trail.2));
        survey.players = trails
            .into_iter()
            .map(|(name, is_recorder, _, mut path)| {
                let mut tolerance = 0.2;
                while path.iter().map(|clip| clip.points.len()).sum::<usize>() > MAX_POINTS
                    && tolerance < 100.0
                {
                    for clip in &mut path {
                        clip.points = thin_out(&clip.points, tolerance);
                    }
                    tolerance *= 2.0;
                }
                PlayerTrail {
                    name,
                    is_recorder,
                    path: PlayerPath(std::sync::Arc::new(path)),
                }
            })
            .collect();
        survey
    }
}

#[derive(Debug, Default)]
struct ClipSurvey {
    players: Vec<PlayerWay>,
    seconds: Vec<Moment>,
}

#[derive(Debug)]
struct PlayerWay {
    name: String,
    is_recorder: bool,
    /// How long the player was there.
    ticks: usize,
    points: Vec<PathPoint>,
}

struct Player {
    way: usize,
    position: DVec3,
    yaw_deg: f32,
}

#[derive(Default)]
struct Reader {
    names: HashMap<[u8; 16], String>,
    players: HashMap<i32, Player>,
    /// The recording player until its real entity id is known.
    recorder: Option<i32>,
    ways: Vec<PlayerWay>,
    /// Block changes that wait for the end of their tick, when all players have moved.
    edits: Vec<DVec3>,
    seconds: Vec<Moment>,
    /// Where each player was at the start of the current second.
    second_start: HashMap<i32, DVec3>,
}

fn read_clip(clip: &FlashbackClipRef, cancelled: &AtomicBool) -> Result<ClipSurvey> {
    let opened = VirtualClip::open(&clip.path)?;
    let mut reader = Reader::default();
    for info in opened.archive.segments() {
        if cancelled.load(Ordering::Relaxed) {
            break;
        }
        let segment = opened.archive.load_segment(info.index)?;
        reader.read_segment(&segment, &opened.protocol, info.start_tick as u32);
    }
    let mut survey = ClipSurvey {
        players: reader.ways,
        seconds: reader.seconds,
    };
    for player in &mut survey.players {
        player.points = thin_out(&player.points, 0.05);
    }
    survey
        .players
        .retain(|player| !player.points.is_empty() && !player.name.is_empty());
    Ok(survey)
}

impl Reader {
    fn read_segment(&mut self, segment: &ParsedSegment, protocol: &ProtocolTable, start: u32) {
        // Every segment begins with all entities that are there.
        self.players.clear();
        self.recorder = None;
        for &action in &segment.snapshot_actions {
            if let Some(name) = segment.action_name(action) {
                self.read_action(name, segment.payload(action), protocol);
            }
        }
        self.edits.clear();
        let mut tick = start;
        for &action in &segment.tick_actions {
            let Some(name) = segment.action_name(action) else {
                continue;
            };
            if name == "flashback:action/next_tick" {
                self.finish_tick(tick);
                tick += 1;
            } else {
                self.read_action(name, segment.payload(action), protocol);
            }
        }
        self.finish_tick(tick);
    }

    fn finish_tick(&mut self, tick: u32) {
        let second = tick as usize / 20;
        if self.seconds.len() <= second {
            self.seconds.resize(second + 1, Moment::default());
            self.second_start.clear();
        }
        let moment = &mut self.seconds[second];
        for (id, player) in &self.players {
            let start = *self.second_start.entry(*id).or_insert(player.position);
            moment.moved = moment.moved.max(start.distance(player.position) as f32);
            let way = &mut self.ways[player.way];
            let point = PathPoint {
                tick,
                position: player.position.as_vec3(),
                yaw_deg: player.yaw_deg,
            };
            match way.points.last_mut() {
                // Both sides of a segment border describe the same tick.
                Some(last) if last.tick >= tick => {
                    *last = PathPoint {
                        tick: last.tick,
                        ..point
                    }
                }
                _ => {
                    way.ticks += 1;
                    way.points.push(point);
                }
            }
        }
        let near = |place: &&DVec3| {
            (self.players.values()).any(|player| player.position.distance(**place) < REACH)
        };
        moment.edits += self.edits.iter().filter(near).count() as u32;
        self.edits.clear();
    }

    fn way(&mut self, name: String, is_recorder: bool) -> usize {
        if let Some(index) = self.ways.iter().position(|way| way.name == name) {
            self.ways[index].is_recorder |= is_recorder;
            return index;
        }
        self.ways.push(PlayerWay {
            name,
            is_recorder,
            ticks: 0,
            points: Vec::new(),
        });
        self.ways.len() - 1
    }

    fn read_action(&mut self, name: &str, payload: &[u8], protocol: &ProtocolTable) {
        match name {
            "flashback:action/level_chunk_cached" => return,
            "flashback:action/game_packet" => {
                // Terrain is most of a recording and says nothing about players.
                let id = BinReader::new(payload).read_varint();
                if id.is_ok_and(|id| id == protocol.play_ids.level_chunk_with_light) {
                    return;
                }
            }
            _ => {}
        }
        match decode_flashback_action(name, payload, protocol, None) {
            Ok(DecodedFlashbackAction::GamePacket(packet)) => match packet {
                DecodedPlayPacket::Entity(event) => self.read_event(event),
                DecodedPlayPacket::BlockUpdate(block) => self.edit(&block),
                DecodedPlayPacket::SectionBlocksUpdate(blocks) => {
                    blocks.iter().for_each(|block| self.edit(block));
                }
                _ => {}
            },
            Ok(DecodedFlashbackAction::MoveEntities(events)) => {
                events.into_iter().for_each(|event| self.read_event(event));
            }
            Ok(DecodedFlashbackAction::CreateLocalPlayer {
                uuid,
                name,
                position,
                yaw_deg,
                ..
            }) => {
                let name = match self.names.get(&uuid) {
                    Some(known) if name.is_empty() => known.clone(),
                    _ => name,
                };
                let way = self.way(name, true);
                let id = *self.recorder.get_or_insert(-1);
                self.players.insert(
                    id,
                    Player {
                        way,
                        position,
                        yaw_deg,
                    },
                );
            }
            Ok(DecodedFlashbackAction::AccuratePlayerPosition {
                entity_id,
                position,
                yaw_deg,
                ..
            }) => {
                if let Some(old) = self.recorder.filter(|old| *old != entity_id)
                    && let Some(player) = self.players.remove(&old)
                {
                    self.players.insert(entity_id, player);
                    if let Some(start) = self.second_start.remove(&old) {
                        self.second_start.insert(entity_id, start);
                    }
                }
                self.recorder = Some(entity_id);
                self.place(entity_id, position, Some(yaw_deg));
            }
            _ => {}
        }
    }

    fn edit(&mut self, block: &crate::types::BlockUpdate) {
        self.edits.push(DVec3::new(
            f64::from(block.x) + 0.5,
            f64::from(block.y) + 0.5,
            f64::from(block.z) + 0.5,
        ));
    }

    fn place(&mut self, id: i32, position: DVec3, yaw_deg: Option<f32>) {
        if let Some(player) = self.players.get_mut(&id) {
            player.position = position;
            player.yaw_deg = yaw_deg.unwrap_or(player.yaw_deg);
        }
    }

    fn read_event(&mut self, event: EntityEvent) {
        match event {
            EntityEvent::Spawn(entity) if entity.is_player => {
                let known = entity.uuid.and_then(|uuid| self.names.get(&uuid));
                if let Some(name) = known.cloned().or(entity.username) {
                    let way = self.way(name, false);
                    self.players.insert(
                        entity.entity_id,
                        Player {
                            way,
                            position: entity.position,
                            yaw_deg: entity.yaw_deg,
                        },
                    );
                }
            }
            EntityEvent::MoveAbsolute {
                entity_id,
                position,
                yaw_deg,
                ..
            } => self.place(entity_id, position, yaw_deg),
            EntityEvent::MoveDelta {
                entity_id,
                dx,
                dy,
                dz,
                yaw_deg,
                ..
            } => {
                if let Some(player) = self.players.get(&entity_id) {
                    let position = player.position + DVec3::new(dx, dy, dz);
                    self.place(entity_id, position, yaw_deg);
                }
            }
            EntityEvent::Rotate {
                entity_id,
                yaw_deg: Some(yaw),
                ..
            } => {
                if let Some(player) = self.players.get_mut(&entity_id) {
                    player.yaw_deg = yaw;
                }
            }
            EntityEvent::Remove(ids) => {
                for id in ids {
                    self.players.remove(&id);
                }
            }
            EntityEvent::PlayerName { uuid, name } => {
                self.names.insert(uuid, name);
            }
            EntityEvent::PlayerProfiles(profiles) => {
                for profile in profiles {
                    self.names.insert(profile.uuid, profile.username);
                }
            }
            _ => {}
        }
    }
}

/// Leaves out points that lie between their neighbours, within `tolerance` blocks and a few
/// degrees.
fn thin_out(points: &[PathPoint], tolerance: f32) -> Vec<PathPoint> {
    /// Keeps the search short. Longer lines only need a few more points.
    const LONGEST: usize = 1200;
    /// A turn is as visible as a step of this many blocks per degree.
    const BLOCKS_PER_DEGREE: f32 = 0.01;
    if points.len() < 3 {
        return points.to_vec();
    }
    let mut keep = vec![false; points.len()];
    let mut open: Vec<(usize, usize)> = (0..points.len() - 1)
        .step_by(LONGEST)
        .map(|from| (from, (from + LONGEST).min(points.len() - 1)))
        .collect();
    for &(from, to) in &open {
        (keep[from], keep[to]) = (true, true);
    }
    while let Some((from, to)) = open.pop() {
        let (a, b) = (points[from], points[to]);
        let span = (b.tick - a.tick).max(1) as f32;
        let turn = (b.yaw_deg - a.yaw_deg + 180.0).rem_euclid(360.0) - 180.0;
        let far = (from + 1..to)
            .map(|index| {
                let point = points[index];
                let t = (point.tick - a.tick) as f32 / span;
                let way: Vec3 = a.position.lerp(b.position, t) - point.position;
                let yaw = a.yaw_deg + turn * t - point.yaw_deg;
                let yaw = (yaw + 180.0).rem_euclid(360.0) - 180.0;
                (index, way.length().max(yaw.abs() * BLOCKS_PER_DEGREE))
            })
            .max_by(|x, y| x.1.total_cmp(&y.1));
        if let Some((index, error)) = far
            && error > tolerance
        {
            keep[index] = true;
            open.extend([(from, index), (index, to)]);
        }
    }
    (points.iter().zip(keep))
        .filter_map(|(point, keep)| keep.then_some(*point))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_keeps_its_corners_only() {
        let points: Vec<_> = (0..5000_u32)
            .map(|tick| PathPoint {
                tick,
                position: Vec3::new(
                    tick.min(2000) as f32,
                    64.0,
                    tick.saturating_sub(2000) as f32,
                ),
                yaw_deg: if tick < 2000 { 270.0 } else { 0.0 },
            })
            .collect();
        let thin = thin_out(&points, 0.05);
        assert!(thin.len() < 12, "{} points", thin.len());
        assert_eq!((thin[0], *thin.last().unwrap()), (points[0], points[4999]));
        assert!(thin.iter().any(|point| point.tick == 2000));
    }

    #[test]
    fn seconds_know_who_moved_and_which_blocks_belong_to_players() {
        let mut reader = Reader::default();
        let way = reader.way("Ann".into(), true);
        let player = Player {
            way,
            position: DVec3::ZERO,
            yaw_deg: 0.0,
        };
        reader.players.insert(1, player);
        for tick in 0..60 {
            if tick >= 40 {
                reader.place(1, DVec3::X * f64::from(tick - 39), None);
            }
            if tick == 10 {
                reader.edits = vec![DVec3::ONE, DVec3::ONE * 100.0];
            }
            reader.finish_tick(tick);
        }
        assert_eq!(reader.seconds.len(), 3);
        assert_eq!(reader.seconds[0].edits, 1);
        assert_eq!(reader.seconds[1], Moment::default());
        assert!(reader.seconds[2].moved > 15.0);
        assert_eq!(reader.ways[0].points.len(), 60);
    }

    /// A recorder that walks for two seconds and then stands still for two minutes.
    fn recording(folder: &std::path::Path) {
        let place = |x: f64| {
            let mut bytes = Vec::new();
            for value in [x, 64.0, 0.0] {
                bytes.extend(value.to_be_bytes());
            }
            for value in [90.0_f32, 0.0] {
                bytes.extend(value.to_be_bytes());
            }
            bytes
        };
        let mut player = vec![7; 16];
        player.extend(place(0.0));
        player.extend(0.0_f32.to_be_bytes());
        player.extend([0; 24]);
        player.extend([7; 16]);
        player.extend([3, b'A', b'n', b'n', 0]);
        let mut ticks: Vec<(i32, Vec<u8>)> = Vec::new();
        for tick in 0..2440 {
            ticks.push((0, Vec::new()));
            if tick < 40 {
                // Entity 5, moved by a whole block, in one dimension without a name.
                let mut entry = vec![1, 0, 1, 5];
                entry.extend(place(f64::from(tick + 1)));
                entry.extend(90.0_f32.to_be_bytes());
                entry.push(1);
                ticks.push((2, entry));
            }
        }
        let mut accurate = vec![5, 1];
        accurate.extend(place(0.0));
        let ticks: Vec<(i32, &[u8])> = std::iter::once((3, accurate.as_slice()))
            .chain(ticks.iter().map(|(id, bytes)| (*id, bytes.as_slice())))
            .collect();
        let segment = crate::archive::tests::build_segment(
            &[
                "flashback:action/next_tick",
                "flashback:action/create_local_player",
                "flashback:action/move_entities",
                "flashback:action/accurate_player_position_optional",
            ],
            &[(1, &player)],
            &ticks,
        );
        std::fs::write(folder.join("c0.flashback"), segment).unwrap();
        let metadata = r#"{"uuid":"a","name":"Walk","version_string":"26.3","data_version":5023,
            "protocol_version":777,"total_ticks":2440,"chunks":{"c0.flashback":{"duration":2440}}}"#;
        std::fs::write(folder.join("metadata.json"), metadata).unwrap();
    }

    #[test]
    fn a_player_who_stopped_long_ago_is_where_they_stopped() {
        let folder = std::env::temp_dir().join(format!("stage_survey_{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        recording(&folder);
        // Jumping there must not lose the moves on the way.
        let clip = VirtualClip::open(&folder).unwrap();
        let mut playback = crate::VirtualTimelinePlayer::new(vec![clip]);
        let delta = playback.seek_to_tick(2000).unwrap();
        assert_eq!(delta.player_entities()[0].position.x, 40.0);

        let read = read_clip_at(folder.to_str().unwrap());
        std::fs::remove_dir_all(&folder).unwrap();
        assert_eq!(read.players.len(), 1);
        let ann = &read.players[0];
        assert!(ann.is_recorder && ann.name == "Ann" && ann.points.len() < 8);
        assert_eq!(ann.points.last().unwrap().position.x, 40.0);
        let moved: Vec<_> = read
            .seconds
            .iter()
            .map(|second| second.moved > 1.0)
            .collect();
        assert_eq!(moved[..4], [true, true, false, false]);
    }

    /// Reads real recordings: `STAGE_SURVEY=path cargo test -p stage-replay -- --ignored`.
    #[test]
    #[ignore = "needs a recording"]
    fn surveys_a_recording() {
        let Ok(path) = std::env::var("STAGE_SURVEY") else {
            return;
        };
        let started = std::time::Instant::now();
        let clip = VirtualClip::open(&path).unwrap();
        let total = clip.archive.total_ticks();
        let read = read_clip_at(&path);
        println!("{total} ticks in {:?}", started.elapsed());
        for player in &read.players {
            println!(
                "{} recorder={} ticks={} points={}",
                player.name,
                player.is_recorder,
                player.ticks,
                player.points.len()
            );
        }
        let edits: u32 = read.seconds.iter().map(|second| second.edits).sum();
        let idle = read
            .seconds
            .iter()
            .filter(|second| second.edits == 0 && second.moved < 0.5);
        println!(
            "{} seconds, {edits} edits, {} idle",
            read.seconds.len(),
            idle.count()
        );
        // The same positions as the player for playback.
        let mut playback = crate::VirtualTimelinePlayer::new(vec![clip]);
        for part in 1..8 {
            let tick = total * part / 8;
            let delta = playback.seek_to_tick(tick).unwrap();
            for entity in delta.player_entities() {
                let name = entity.username.clone().unwrap_or_default();
                let Some(way) = read.players.iter().find(|player| player.name == name) else {
                    panic!("{name} is missing");
                };
                let next = way
                    .points
                    .partition_point(|point| u64::from(point.tick) <= tick);
                let after = way.points.get(next).unwrap_or(way.points.last().unwrap());
                let before = way.points[next.saturating_sub(1)];
                let span = (after.tick - before.tick).max(1) as f32;
                let t = ((tick as f32 - before.tick as f32) / span).clamp(0.0, 1.0);
                let place = before.position.lerp(after.position, t);
                let error = place.distance(entity.position_f32());
                println!("tick {tick} {name}: {error:.3} blocks off");
                assert!(error < 0.2);
            }
        }
    }

    fn read_clip_at(path: &str) -> ClipSurvey {
        let mut clip = stage_types::StageProject::demo_citadel().clips[0].clone();
        clip.path = path.to_owned();
        read_clip(&clip, &AtomicBool::new(false)).unwrap()
    }
}
