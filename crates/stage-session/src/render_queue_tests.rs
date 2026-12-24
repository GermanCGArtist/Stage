use super::*;
use stage_encode::ResolvedBackend;

fn input(_: &StageProject) -> ExportInput {
    ExportInput::new(None)
}

/// Writes the project name as the "video", one letter per frame. Waits at a file named `hold`.
fn fake() -> Renderer {
    Arc::new(|project, output, _, progress, cancel| {
        let hold = output.with_file_name("hold");
        let folder = output;
        let output = &if project.export.codec.is_image_sequence() {
            std::fs::create_dir(folder)?;
            folder.join("frame_00001.png")
        } else {
            folder.to_owned()
        };
        std::fs::write(output, "half")?;
        for frame in 1..=3 {
            let _ = progress.send(ExportProgress {
                frame,
                total_frames: 3,
                fps: 1.0,
                eta_secs: 0.0,
                encoder_name: "fake".into(),
                backend: ResolvedBackend::Software,
                status: ExportStatus::Encoding,
                preview_rgba: Some((1, 1, vec![0; 4])),
            });
            while hold.exists() && !cancel.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(2));
            }
            if cancel.load(Ordering::Relaxed) {
                bail!("cancelled");
            }
        }
        if project.name == "Broken" {
            bail!("the encoder exploded");
        }
        std::fs::write(output, &project.name)?;
        Ok(())
    })
}

struct Bench {
    dir: tempfile::TempDir,
    project: StageProject,
}

impl Bench {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let mut project = StageProject::demo_citadel();
        project.name = "First".into();
        project.export.output_path = dir.path().join("out/video.mp4").display().to_string();
        std::fs::create_dir_all(dir.path().join("out")).unwrap();
        Self { dir, project }
    }

    fn open(&self) -> RenderQueue {
        RenderQueue::open_in(&self.dir.path().join("queue"), "editor", fake())
    }

    fn out(&self, name: &str) -> PathBuf {
        self.dir.path().join("out").join(name)
    }

    fn files(&self) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(self.dir.path().join("out"))
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    }
}

fn wait(queue: &mut RenderQueue, mut done: impl FnMut(&RenderQueue) -> bool) {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        queue.poll(input);
        if done(queue) {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "the queue hangs: {:?}",
            queue.jobs
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn states(queue: &RenderQueue) -> Vec<JobState> {
    queue.jobs().iter().map(|job| job.state).collect()
}

#[test]
fn jobs_render_the_project_as_it_was_when_added_and_never_replace_a_file() {
    let mut bench = Bench::new();
    std::fs::write(bench.out("video.mp4"), "precious").unwrap();
    let mut queue = bench.open();
    let first = queue.add(&bench.project, None).unwrap().clone();
    assert_eq!(first.output, bench.out("video (2).mp4"));
    assert!(first.message.unwrap().contains("video.mp4"));
    bench.project.name = "Second".into();
    let second = queue.add(&bench.project, None).unwrap().clone();
    assert_eq!(second.output, bench.out("video (3).mp4"));
    bench.project.name = "Edited later".into();
    // Another program takes the name while the job runs.
    std::fs::write(bench.out("hold"), "").unwrap();
    wait(&mut queue, |queue| queue.jobs()[0].progress.frame > 0);
    assert!(queue.take_picture().is_some());
    std::fs::write(bench.out("video (2).mp4"), "also precious").unwrap();
    std::fs::remove_file(bench.out("hold")).unwrap();

    wait(&mut queue, |queue| !queue.is_busy());
    assert_eq!(states(&queue), [JobState::Completed; 2]);
    let read = |name: &str| std::fs::read_to_string(bench.out(name)).unwrap();
    assert_eq!(read("video.mp4"), "precious");
    assert_eq!(read("video (2).mp4"), "also precious");
    assert_eq!(
        std::fs::read_to_string(&queue.jobs()[0].output).unwrap(),
        "First"
    );
    assert_eq!(read("video (3).mp4"), "Second");
    assert_eq!(bench.files().len(), 4, "{:?}", bench.files());
}

#[test]
fn image_sequences_become_folders_that_never_mix_with_others() {
    let mut bench = Bench::new();
    bench.project.export.codec = stage_types::VideoCodec::PngSequence;
    std::fs::create_dir(bench.out("video")).unwrap();
    std::fs::write(bench.out("video/frame_00001.png"), "precious").unwrap();
    let mut queue = bench.open();
    queue.add(&bench.project, None).unwrap();
    bench.project.name = "Broken".into();
    queue.add(&bench.project, None).unwrap();
    wait(&mut queue, |queue| !queue.is_busy());
    assert_eq!(states(&queue), [JobState::Completed, JobState::Failed]);
    let read = |name: &str| std::fs::read_to_string(bench.out(name)).unwrap();
    assert_eq!(read("video/frame_00001.png"), "precious");
    assert_eq!(read("video (2)/frame_00001.png"), "First");
    // The folder of the failed job is gone.
    assert_eq!(bench.files(), ["video", "video (2)"]);

    // Files of somebody else are never deleted.
    let partial = bench.out("x.stage-1-1.partial.images");
    std::fs::create_dir(&partial).unwrap();
    std::fs::write(partial.join("notes.txt"), "mine").unwrap();
    std::fs::write(partial.join("frame_00001.png"), "").unwrap();
    assert!(!remove_partial(&partial));
    assert_eq!(std::fs::read_dir(&partial).unwrap().count(), 1);
}

#[test]
fn one_job_can_be_cancelled_and_restarted_while_the_others_go_on() {
    let mut bench = Bench::new();
    let mut queue = bench.open();
    std::fs::write(bench.out("hold"), "").unwrap();
    let first = queue.add(&bench.project, None).unwrap().id;
    bench.project.name = "Second".into();
    bench.project.export.output_path = bench.out("second.mp4").display().to_string();
    let second = queue.add(&bench.project, None).unwrap().id;
    let third = queue.add(&bench.project, None).unwrap().id;
    wait(&mut queue, |queue| queue.jobs()[0].progress.frame > 0);
    assert!(queue.remove(first).is_err());
    queue.cancel(first).unwrap();
    queue.cancel(third).unwrap();
    wait(&mut queue, |queue| {
        queue.job(first).unwrap().state == JobState::Cancelled
    });
    std::fs::remove_file(bench.out("hold")).unwrap();
    wait(&mut queue, |queue| !queue.is_busy());
    assert_eq!(queue.job(second).unwrap().state, JobState::Completed);
    assert_eq!(bench.files(), ["second.mp4"]);

    queue.restart(first).unwrap();
    assert!(queue.restart(second).is_err());
    wait(&mut queue, |queue| !queue.is_busy());
    assert_eq!(bench.files(), ["second.mp4", "video.mp4"]);
    queue.remove_finished();
    assert_eq!(states(&queue), [JobState::Cancelled]);
}

#[test]
fn a_restart_keeps_waiting_jobs_paused_and_marks_the_running_one() {
    let mut bench = Bench::new();
    std::fs::write(bench.out("hold"), "").unwrap();
    let mut queue = bench.open();
    queue.add(&bench.project, None).unwrap();
    bench.project.name = "Second".into();
    queue.add(&bench.project, None).unwrap();
    wait(&mut queue, |queue| queue.jobs()[0].progress.frame > 0);
    // What a crash leaves on disk.
    let list = bench.dir.path().join("queue/editor/queue.json");
    let crashed = std::fs::read(&list).unwrap();
    let partial = queue.jobs()[0].partial.clone().unwrap();
    drop(queue);
    std::fs::write(&list, crashed).unwrap();
    std::fs::write(&partial, "half").unwrap();
    std::fs::remove_file(bench.out("hold")).unwrap();

    let mut queue = bench.open();
    assert_eq!(states(&queue), [JobState::Interrupted, JobState::Pending]);
    assert!(!partial.exists());
    assert!(queue.is_paused() && queue.poll(input).is_empty());
    queue.set_paused(false);
    let interrupted = queue.jobs()[0].id;
    queue.restart(interrupted).unwrap();
    wait(&mut queue, |queue| !queue.is_busy());
    assert_eq!(states(&queue), [JobState::Completed; 2]);
    // New jobs never reuse an id.
    assert_eq!(queue.add(&bench.project, None).unwrap().id, 3);
}

#[test]
fn closing_stage_interrupts_the_running_job() {
    let bench = Bench::new();
    std::fs::write(bench.out("hold"), "").unwrap();
    let mut queue = bench.open();
    queue.add(&bench.project, None).unwrap();
    wait(&mut queue, |queue| queue.jobs()[0].progress.frame > 0);
    drop(queue);
    assert_eq!(bench.files(), ["hold"]);
    assert_eq!(states(&bench.open()), [JobState::Interrupted]);
}

#[test]
fn missing_files_are_reported_when_adding_and_when_starting() {
    let mut bench = Bench::new();
    let clip = bench.dir.path().join("clip.zip");
    std::fs::write(&clip, "zip").unwrap();
    bench.project.clips[0].source_kind = ClipSourceKind::FlashbackZip;
    bench.project.clips[0].path = clip.display().to_string();
    let mut queue = bench.open();
    let id = queue.add(&bench.project, None).unwrap().id;
    std::fs::remove_file(&clip).unwrap();
    let error = queue.add(&bench.project, None).unwrap_err().to_string();
    assert!(error.contains("clip.zip"), "{error}");
    wait(&mut queue, |queue| !queue.is_busy());
    let job = queue.job(id).unwrap();
    assert_eq!(job.state, JobState::Failed);
    assert!(job.message.as_ref().unwrap().contains("clip.zip"));
    assert!(queue.restart(id).is_err());
    std::fs::write(&clip, "zip").unwrap();
    queue.restart(id).unwrap();
    wait(&mut queue, |queue| !queue.is_busy());
    assert_eq!(states(&queue), [JobState::Completed]);

    bench.project.export.output_path = " ".into();
    assert!(queue.add(&bench.project, None).is_err());
}

#[test]
fn a_failure_is_kept_and_the_next_job_still_runs() {
    let mut bench = Bench::new();
    bench.project.name = "Broken".into();
    let mut queue = bench.open();
    queue.add(&bench.project, None).unwrap();
    bench.project.name = "Fine".into();
    queue.add(&bench.project, None).unwrap();
    wait(&mut queue, |queue| !queue.is_busy());
    assert_eq!(states(&queue), [JobState::Failed, JobState::Completed]);
    assert_eq!(
        queue.jobs()[0].message.as_deref(),
        Some("the encoder exploded")
    );
    assert_eq!(bench.files(), ["video (2).mp4"]);
}

#[test]
fn two_open_copies_keep_separate_lists_that_are_joined_later() {
    let mut bench = Bench::new();
    let mut first = bench.open();
    let mut second = bench.open();
    first.set_paused(true);
    second.set_paused(true);
    first.add(&bench.project, None).unwrap();
    bench.project.name = "From the second".into();
    second.add(&bench.project, None).unwrap();
    assert_eq!((first.jobs().len(), second.jobs().len()), (1, 1));
    drop((first, second));

    let mut queue = bench.open();
    let names: Vec<&str> = queue.jobs().iter().map(|job| job.name.as_str()).collect();
    assert_eq!(names, ["First", "From the second"]);
    queue.set_paused(false);
    wait(&mut queue, |queue| !queue.is_busy());
    assert_eq!(states(&queue), [JobState::Completed; 2]);
    drop(queue);
    assert_eq!(bench.open().jobs().len(), 2);
}

#[test]
fn a_damaged_list_is_set_aside() {
    let bench = Bench::new();
    drop(bench.open());
    let folder = bench.dir.path().join("queue/editor");
    std::fs::write(folder.join(LIST), "{ not json").unwrap();
    let mut queue = bench.open();
    assert!(queue.take_problem().unwrap().contains("damaged"));
    assert!(folder.join("queue.damaged.json").exists());
    queue.add(&bench.project, None).unwrap();
}
