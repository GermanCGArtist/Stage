//! Non-blocking background replay streamer (`AsyncReplayStream`).
//!
//! Moves `VirtualTimelinePlayer` decoding and chunk-cache I/O off the UI thread onto a
//! dedicated `stage-replay-stream` thread with:
//! - Coalescing latest-target-tick slot (`request_seek` overwrites any unstarted target so
//!   rapid timeline scrubbing or high-speed timelapse playback never builds a backlog).
//! - Non-blocking `poll_delta()` FIFO delivery of completed `ReplayFrameDelta`s.
//! - Automatic background lookahead prefetch of `segment_idx + 1` once playback passes
//!   75% of the current segment (running on a dedicated `stage-replay-prefetch` thread so
//!   prefetching never stalls an interactive seek).

use std::any::Any;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};

use crossbeam_channel::{Receiver, Sender, unbounded};
use parking_lot::{Condvar, Mutex, RwLock};
use stage_types::FlashbackClipRef;
use tracing::warn;

use crate::archive::FlashbackArchive;
use crate::protocol::ProtocolTable;
use crate::stitcher::VirtualTimelinePlayer;
use crate::types::{EntitySnapshot, LocalPlayerPov, ReplayFrameDelta, Result};

/// Event emitted by [`AsyncReplayStream::poll_delta`].
#[derive(Debug, Clone)]
pub enum AsyncReplayEvent {
    Delta(Box<ReplayFrameDelta>),
    Error(String),
}

struct TrimCommand {
    clip_idx: usize,
    trim_in: u64,
    trim_out: u64,
}

struct SeekMailbox {
    /// Latest coalesced target tick requested by the caller.
    pending_target: Option<u64>,
    /// Optional pending clip trim update.
    pending_trims: Vec<TrimCommand>,
    /// Signals the worker thread to exit cleanly on `Drop`.
    shutdown: bool,
}

struct SharedState {
    mailbox: Mutex<SeekMailbox>,
    wake: Condvar,
    busy: AtomicBool,
    total_ticks: AtomicU64,
    clip_count: usize,
    active_protocol: RwLock<Arc<ProtocolTable>>,
    player_entities: RwLock<Vec<EntitySnapshot>>,
    local_player: RwLock<Option<LocalPlayerPov>>,
    last_error: RwLock<Option<String>>,
}

struct PrefetchMailbox {
    next: Option<(Arc<FlashbackArchive>, usize)>,
    shutdown: bool,
}

enum StreamRx {
    Raw(Receiver<AsyncReplayEvent>),
    Prepared(Receiver<std::result::Result<Box<dyn Any + Send>, String>>),
}

impl StreamRx {
    #[inline]
    fn is_empty(&self) -> bool {
        match self {
            Self::Raw(rx) => rx.is_empty(),
            Self::Prepared(rx) => rx.is_empty(),
        }
    }
}

/// Asynchronous background streamer wrapping [`VirtualTimelinePlayer`].
pub struct AsyncReplayStream {
    shared: Arc<SharedState>,
    rx: StreamRx,
    worker: Option<JoinHandle<()>>,
    prefetch_mailbox: Arc<(Mutex<PrefetchMailbox>, Condvar)>,
    prefetch_worker: Option<JoinHandle<()>>,
}

impl AsyncReplayStream {
    /// Spawn a background `stage-replay-stream` worker owning `player`.
    pub fn spawn(player: VirtualTimelinePlayer) -> Self {
        let (tx, rx): (Sender<AsyncReplayEvent>, Receiver<AsyncReplayEvent>) = unbounded();
        Self::spawn_inner(player, StreamRx::Raw(rx), move |res| match res {
            Ok(delta) => {
                let _ = tx.send(AsyncReplayEvent::Delta(Box::new(delta)));
            }
            Err(msg) => {
                let _ = tx.send(AsyncReplayEvent::Error(msg));
            }
        })
    }

    /// Spawn a background `stage-replay-stream` worker that also runs `prepare` on each decoded
    /// [`ReplayFrameDelta`] inside the worker thread before delivering the result via
    /// [`Self::poll_prepared`].
    ///
    /// Downstream crates can use this to offload CPU-heavy chunk preparation/hashing off the UI
    /// thread without introducing a dependency cycle from `stage-replay` to `stage-world`.
    pub fn spawn_with_prepare<T, F>(player: VirtualTimelinePlayer, mut prepare: F) -> Self
    where
        T: Send + 'static,
        F: FnMut(ReplayFrameDelta) -> T + Send + 'static,
    {
        let (tx, rx) = unbounded();
        Self::spawn_inner(player, StreamRx::Prepared(rx), move |res| match res {
            Ok(delta) => {
                let prepared = prepare(delta);
                let _ = tx.send(Ok(Box::new(prepared) as Box<dyn Any + Send>));
            }
            Err(msg) => {
                let _ = tx.send(Err(msg));
            }
        })
    }

    fn spawn_inner<F>(mut player: VirtualTimelinePlayer, rx: StreamRx, mut on_event: F) -> Self
    where
        F: FnMut(std::result::Result<ReplayFrameDelta, String>) + Send + 'static,
    {
        let total_ticks = player.total_ticks();
        let clip_count = player.clip_count();
        let active_protocol = player.active_protocol();

        let shared = Arc::new(SharedState {
            mailbox: Mutex::new(SeekMailbox {
                pending_target: None,
                pending_trims: Vec::new(),
                shutdown: false,
            }),
            wake: Condvar::new(),
            busy: AtomicBool::new(false),
            total_ticks: AtomicU64::new(total_ticks),
            clip_count,
            active_protocol: RwLock::new(active_protocol),
            player_entities: RwLock::new(Vec::new()),
            local_player: RwLock::new(None),
            last_error: RwLock::new(None),
        });

        let prefetch_mailbox = Arc::new((
            Mutex::new(PrefetchMailbox {
                next: None,
                shutdown: false,
            }),
            Condvar::new(),
        ));

        let pf_shared = Arc::clone(&prefetch_mailbox);
        let prefetch_worker = thread::Builder::new()
            .name("stage-replay-prefetch".into())
            .spawn(move || {
                loop {
                    let job = {
                        let (lock, cvar) = &*pf_shared;
                        let mut guard = lock.lock();
                        while guard.next.is_none() && !guard.shutdown {
                            cvar.wait(&mut guard);
                        }
                        if guard.shutdown {
                            break;
                        }
                        guard.next.take()
                    };
                    if let Some((archive, seg_idx)) = job
                        && let Err(e) = archive.prefetch_segment(seg_idx)
                    {
                        warn!("Background segment prefetch (seg {seg_idx}) failed: {e}");
                    }
                }
            })
            .ok();

        let worker_shared = Arc::clone(&shared);
        let worker_pf = Arc::clone(&prefetch_mailbox);

        let worker = thread::Builder::new()
            .name("stage-replay-stream".into())
            .spawn(move || {
                let mut last_prefetched: Option<(usize, usize)> = None;

                loop {
                    let (target_opt, trims) = {
                        let mut guard = worker_shared.mailbox.lock();
                        while guard.pending_target.is_none()
                            && guard.pending_trims.is_empty()
                            && !guard.shutdown
                        {
                            worker_shared.busy.store(false, Ordering::Release);
                            worker_shared.wake.wait(&mut guard);
                        }
                        if guard.shutdown {
                            worker_shared.busy.store(false, Ordering::Release);
                            break;
                        }
                        worker_shared.busy.store(true, Ordering::Release);
                        let trims = std::mem::take(&mut guard.pending_trims);
                        let target = guard.pending_target.take();
                        (target, trims)
                    };

                    for t in trims {
                        player.set_clip_trim(t.clip_idx, t.trim_in, t.trim_out);
                        worker_shared
                            .total_ticks
                            .store(player.total_ticks(), Ordering::Release);
                    }

                    if let Some(target_tick) = target_opt {
                        match player.seek_to_tick(target_tick) {
                            Ok(delta) => {
                                *worker_shared.active_protocol.write() = player.active_protocol();
                                *worker_shared.player_entities.write() = player.player_entities();
                                *worker_shared.local_player.write() = player.local_player();
                                *worker_shared.last_error.write() = None;

                                // Trigger background lookahead prefetch once playback passes 75% of segment
                                if let Some((clip_idx, seg_idx, seg_tick, seg_dur)) =
                                    player.current_segment_progress()
                                    && seg_dur > 0
                                    && seg_tick.saturating_mul(4) >= seg_dur.saturating_mul(3)
                                    && let Some(clip) = player.clips().get(clip_idx)
                                    && seg_idx + 1 < clip.archive.segments().len()
                                {
                                    let next_key = (clip_idx, seg_idx + 1);
                                    if last_prefetched != Some(next_key) {
                                        last_prefetched = Some(next_key);
                                        let (lock, cvar) = &*worker_pf;
                                        let mut pf_guard = lock.lock();
                                        pf_guard.next =
                                            Some((Arc::clone(&clip.archive), seg_idx + 1));
                                        cvar.notify_one();
                                    }
                                }

                                on_event(Ok(delta));
                            }
                            Err(e) => {
                                let msg = e.to_string();
                                *worker_shared.last_error.write() = Some(msg.clone());
                                on_event(Err(msg));
                            }
                        }
                    }

                    // Mark idle only if no new request arrived while we were decoding
                    let guard = worker_shared.mailbox.lock();
                    if guard.pending_target.is_none() && guard.pending_trims.is_empty() {
                        worker_shared.busy.store(false, Ordering::Release);
                    }
                }
            })
            .expect("failed to spawn stage-replay-stream worker thread");

        Self {
            shared,
            rx,
            worker: Some(worker),
            prefetch_mailbox,
            prefetch_worker,
        }
    }

    /// Lazily open clips from paths and start the async background streamer.
    pub fn from_paths<P: AsRef<Path>>(paths: &[P]) -> Result<Self> {
        let player = VirtualTimelinePlayer::from_paths(paths)?;
        Ok(Self::spawn(player))
    }

    /// Lazily open enabled real clips from `FlashbackClipRef`s (skipping corrupt/0-tick clips)
    /// and start the async background streamer.
    pub fn from_clip_refs(refs: &[FlashbackClipRef]) -> Result<Self> {
        let player = VirtualTimelinePlayer::from_clip_refs(refs)?;
        Ok(Self::spawn(player))
    }

    /// Queue a non-blocking seek to `global_tick`.
    ///
    /// Coalesces immediately: if a previous request has not started decoding yet, it is
    /// overwritten by `global_tick` so rapid scrubbing never accumulates lag.
    pub fn request_seek(&self, global_tick: u64) {
        let mut guard = self.shared.mailbox.lock();
        guard.pending_target = Some(global_tick);
        self.shared.busy.store(true, Ordering::Release);
        self.shared.wake.notify_one();
    }

    /// Queue a non-blocking clip trim update.
    pub fn set_clip_trim(&self, clip_idx: usize, trim_in: u64, trim_out: u64) {
        let mut guard = self.shared.mailbox.lock();
        guard.pending_trims.push(TrimCommand {
            clip_idx,
            trim_in,
            trim_out,
        });
        self.shared.busy.store(true, Ordering::Release);
        self.shared.wake.notify_one();
    }

    /// Non-blocking poll for the next completed replay delta or error.
    #[inline]
    pub fn poll_delta(&self) -> Option<AsyncReplayEvent> {
        match &self.rx {
            StreamRx::Raw(rx) => rx.try_recv().ok(),
            StreamRx::Prepared(_) => None,
        }
    }

    /// Non-blocking poll for the next prepared replay item emitted by [`Self::spawn_with_prepare`].
    #[inline]
    pub fn poll_prepared<T: 'static>(&self) -> Option<std::result::Result<T, String>> {
        match &self.rx {
            StreamRx::Prepared(rx) => rx.try_recv().ok().map(|res| {
                res.map(|boxed| {
                    *boxed
                        .downcast::<T>()
                        .expect("poll_prepared type must match spawn_with_prepare output type")
                })
            }),
            StreamRx::Raw(_) => None,
        }
    }

    /// Returns `true` until pending replay work and its results have both been drained.
    #[inline]
    pub fn is_busy(&self) -> bool {
        self.shared.busy.load(Ordering::Acquire) || !self.rx.is_empty()
    }

    /// Total stitched ticks across all clips.
    #[inline]
    pub fn total_ticks(&self) -> u64 {
        self.shared.total_ticks.load(Ordering::Acquire)
    }

    /// Number of virtually stitched clips.
    #[inline]
    pub fn clip_count(&self) -> usize {
        self.shared.clip_count
    }

    /// Currently active protocol table.
    pub fn active_protocol(&self) -> Arc<ProtocolTable> {
        Arc::clone(&self.shared.active_protocol.read())
    }

    /// Latest known player entities (local player first) for Jump-to-Player UI.
    pub fn player_entities(&self) -> Vec<EntitySnapshot> {
        self.shared.player_entities.read().clone()
    }

    /// Latest known local player POV pose.
    pub fn local_player(&self) -> Option<LocalPlayerPov> {
        *self.shared.local_player.read()
    }

    /// Last decode error string, if any.
    pub fn last_error(&self) -> Option<String> {
        self.shared.last_error.read().clone()
    }
}

impl Drop for AsyncReplayStream {
    fn drop(&mut self) {
        {
            let mut guard = self.shared.mailbox.lock();
            guard.shutdown = true;
            self.shared.wake.notify_all();
        }
        {
            let (lock, cvar) = &*self.prefetch_mailbox;
            let mut guard = lock.lock();
            guard.shutdown = true;
            cvar.notify_all();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        if let Some(handle) = self.prefetch_worker.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::{Duration, Instant};

    #[test]
    fn async_replay_stream_coalesces_rapid_seeks_and_delivers_final_tick() {
        let clip = PathBuf::from(
            r"C:\Users\PC-Julian\AppData\Local\ModsUndBots\ModsUndBots\data\replays\raw\20261129_192152_job_129\seg_0003_main_manhat_01.zip",
        );
        if !clip.is_file() {
            return;
        }

        let stream = AsyncReplayStream::from_paths(&[&clip]).expect("spawn async stream");
        assert_eq!(stream.clip_count(), 1);
        assert!(stream.total_ticks() > 500);

        // Fire 50 rapid seeks in a tight loop ending at tick 300
        for i in 0..=50u64 {
            stream.request_seek(i * 6);
        }

        let deadline = Instant::now() + Duration::from_secs(30);
        let mut last_tick = None;
        let mut deltas_received = 0usize;

        while Instant::now() < deadline {
            while let Some(ev) = stream.poll_delta() {
                match ev {
                    AsyncReplayEvent::Delta(d) => {
                        last_tick = Some(d.tick);
                        deltas_received += 1;
                    }
                    AsyncReplayEvent::Error(e) => panic!("unexpected async replay error: {e}"),
                }
            }
            if last_tick == Some(300) && !stream.is_busy() {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }

        assert_eq!(last_tick, Some(300), "final coalesced tick must be 300");
        assert!(
            deltas_received <= 10,
            "rapid 51 seeks should coalesce heavily, got {deltas_received} deltas"
        );
        assert!(!stream.player_entities().is_empty());
        assert!(stream.local_player().is_some());
        assert!(stream.last_error().is_none());
    }
}
