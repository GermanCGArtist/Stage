use std::thread::JoinHandle;

use anyhow::{Result, anyhow};
use stage_replay::{ReplayFrameDelta, VirtualTimelinePlayer};
use stage_world::PreparedChunk;

/// One replay step whose chunks are decoded and hashed, ready for the world store.
pub(crate) struct ReplayStep {
    pub delta: ReplayFrameDelta,
    pub chunks: Vec<PreparedChunk>,
}

struct Lookahead {
    tick: u64,
    job: JoinHandle<(VirtualTimelinePlayer, Result<ReplayStep>)>,
}

/// Reads replay steps for offline rendering. During steady playback it decodes the next frame
/// in the background while the current one is meshed and drawn.
pub(crate) struct ReplayFeed {
    /// `None` while a lookahead owns the player.
    player: Option<VirtualTimelinePlayer>,
    lookahead: Option<Lookahead>,
    total_ticks: u64,
    last_time: Option<f64>,
    last_step: Option<f64>,
}

fn read_step(player: &mut VirtualTimelinePlayer, tick: u64) -> Result<ReplayStep> {
    let mut delta = player.seek_to_tick(tick)?;
    let chunks = PreparedChunk::prepare_all(std::mem::take(&mut delta.loaded_chunks));
    Ok(ReplayStep { delta, chunks })
}

impl ReplayFeed {
    pub fn new(player: VirtualTimelinePlayer) -> Self {
        Self {
            total_ticks: player.total_ticks(),
            player: Some(player),
            lookahead: None,
            last_time: None,
            last_step: None,
        }
    }

    pub fn total_ticks(&self) -> u64 {
        self.total_ticks
    }

    /// Returns every step the world must apply, in order, to reach `tick`. A lookahead that
    /// guessed wrong is included, because steps only describe changes since the previous one.
    pub fn read(&mut self, tick: u64) -> Result<Vec<ReplayStep>> {
        let mut steps = Vec::with_capacity(1);
        if let Some(lookahead) = self.lookahead.take() {
            let (player, step) = lookahead
                .job
                .join()
                .map_err(|_| anyhow!("The replay reader stopped unexpectedly"))?;
            self.player = Some(player);
            if let Ok(step) = step {
                steps.push(step);
                if lookahead.tick == tick {
                    return Ok(steps);
                }
            }
        }
        let player = self
            .player
            .as_mut()
            .ok_or_else(|| anyhow!("The replay reader is not available"))?;
        steps.push(read_step(player, tick)?);
        Ok(steps)
    }

    /// Applies one step per tick, for ticks that are far apart. Returns whether it reached the
    /// last one.
    pub fn visit(
        &mut self,
        ticks: &[u64],
        cancelled: impl Fn() -> bool,
        mut apply: impl FnMut(ReplayStep),
    ) -> Result<bool> {
        /// Recordings held in memory at once.
        const TOGETHER: usize = 4;
        let set_prediction = |feed: &mut Self, enabled| {
            if let Some(player) = &mut feed.player {
                player.predict_playback(enabled);
            }
        };
        set_prediction(self, false);
        for group in ticks.chunks(TOGETHER) {
            if cancelled() {
                return Ok(false);
            }
            if let Some(player) = &self.player {
                player.load_together(group);
            }
            for &tick in group {
                self.read(tick)?.into_iter().for_each(&mut apply);
            }
        }
        set_prediction(self, true);
        Ok(true)
    }

    /// Starts decoding the next frame once two equal time steps show steady playback.
    pub fn look_ahead(&mut self, time: f64, current_tick: u64, tick_at: impl Fn(f64) -> u64) {
        let step = self.last_time.replace(time).map(|last| time - last);
        let steady = match (step, self.last_step) {
            (Some(step), Some(last)) => step > 0.0 && (step - last).abs() < 1e-6,
            _ => false,
        };
        if step != Some(0.0) {
            self.last_step = step;
        }
        let Some(step) = step.filter(|_| steady && self.lookahead.is_none()) else {
            return;
        };
        // Guess slightly early: stepping one tick further is cheap, stepping back is not.
        let tick = tick_at(time + step - 1e-9);
        if tick <= current_tick {
            return;
        }
        let Some(mut player) = self.player.take() else {
            return;
        };
        let (send, receive) = std::sync::mpsc::channel::<VirtualTimelinePlayer>();
        let job = std::thread::Builder::new()
            .name("stage-next-frame".into())
            .spawn(move || {
                let mut player = receive
                    .recv()
                    .expect("the player is sent right after spawning");
                let step = read_step(&mut player, tick);
                (player, step)
            });
        match job {
            Ok(job) => {
                if let Err(unsent) = send.send(player) {
                    player = unsent.0;
                    self.player = Some(player);
                    return;
                }
                self.lookahead = Some(Lookahead { tick, job });
            }
            Err(_) => self.player = Some(player),
        }
    }
}
