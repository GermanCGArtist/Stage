//! What is known about the recordings of a project: the players and when something happened.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread::JoinHandle;

use stage_replay::survey::{Survey, SurveyProgress};
use stage_types::FlashbackClipRef;

/// Id and file of each enabled clip.
type Key = Vec<(String, String)>;

fn key(clips: &[FlashbackClipRef]) -> Key {
    clips
        .iter()
        .filter(|clip| clip.enabled)
        .map(|clip| (clip.id.clone(), clip.path.clone()))
        .collect()
}

struct Job {
    key: Key,
    progress: Arc<SurveyProgress>,
    thread: Option<JoinHandle<Option<Survey>>>,
}

impl Drop for Job {
    fn drop(&mut self) {
        self.progress.cancelled.store(true, Ordering::Relaxed);
    }
}

/// Reads recordings in the background and remembers the latest result.
#[derive(Default)]
pub struct Recordings {
    known: Option<(Key, Arc<Survey>)>,
    job: Option<Job>,
}

#[derive(Debug, Clone)]
pub enum Reading {
    Ready(Arc<Survey>),
    /// Clips read so far, and all of them.
    Busy(usize, usize),
}

impl Recordings {
    /// The result for `clips` if it is there already. Never starts to read.
    pub fn known(&mut self, clips: &[FlashbackClipRef]) -> Option<Reading> {
        let wanted = key(clips);
        if let Some(job) = &mut self.job {
            if job.key != wanted {
                self.job = None;
            } else if job.thread.as_ref().is_some_and(JoinHandle::is_finished) {
                let read = job.thread.take().and_then(|thread| thread.join().ok());
                // A crash while reading must not start over again and again.
                self.known = Some((wanted.clone(), Arc::new(read.flatten().unwrap_or_default())));
                self.job = None;
            } else {
                let count = |value: &std::sync::atomic::AtomicUsize| value.load(Ordering::Relaxed);
                return Some(Reading::Busy(
                    count(&job.progress.done),
                    count(&job.progress.total),
                ));
            }
        }
        let (key, survey) = self.known.as_ref()?;
        (*key == wanted).then(|| Reading::Ready(Arc::clone(survey)))
    }

    /// The result for `clips`, which are read in the background if they have to be.
    pub fn read(&mut self, clips: &[FlashbackClipRef]) -> Reading {
        if let Some(reading) = self.known(clips) {
            return reading;
        }
        let progress = Arc::new(SurveyProgress::default());
        let shared = Arc::clone(&progress);
        let own = clips.to_vec();
        let thread = std::thread::Builder::new()
            .name("stage-survey".into())
            .spawn(move || Survey::read(&own, &shared));
        match thread {
            Ok(thread) => {
                self.job = Some(Job {
                    key: key(clips),
                    progress,
                    thread: Some(thread),
                });
                Reading::Busy(0, clips.iter().filter(|clip| clip.enabled).count())
            }
            Err(error) => {
                tracing::warn!("Could not read the recordings: {error}");
                Reading::Ready(Arc::default())
            }
        }
    }
}
