use std::sync::mpsc::{self, Receiver, TryRecvError};

use eframe::egui::{self, Align2, Margin, RichText, Vec2};

use crate::{CliArgs, StageApp, preferences::PreferenceStore};
use stage_ui::{self as theme, Palette, ThemePreset};

struct StartupJob {
    render_state: Option<egui_wgpu::RenderState>,
    cli: CliArgs,
}

enum StartupMessage {
    Phase(&'static str),
    Ready(Box<StageApp>),
}

enum State {
    Waiting {
        job: Option<Box<StartupJob>>,
        painted: bool,
    },
    Loading {
        messages: Receiver<StartupMessage>,
        phase: &'static str,
    },
    Ready(Box<StageApp>),
    Failed(String),
}

pub(crate) struct StartupApp {
    theme: ThemePreset,
    state: State,
}

impl StartupApp {
    pub(crate) fn new(cc: &eframe::CreationContext<'_>, cli: CliArgs) -> Self {
        let preset = cli
            .theme
            .unwrap_or_else(|| PreferenceStore::load().saved().theme());
        theme::apply_theme(&cc.egui_ctx, preset);
        if let Some(scale) = cli.ui_scale {
            cc.egui_ctx.set_zoom_factor(scale);
        }
        Self {
            theme: preset,
            state: State::Waiting {
                job: Some(Box::new(StartupJob {
                    render_state: cc.wgpu_render_state.clone(),
                    cli,
                })),
                painted: false,
            },
        }
    }

    fn start(job: StartupJob, ctx: egui::Context) -> State {
        let (send, messages) = mpsc::channel();
        let worker = std::thread::Builder::new()
            .name("stage-startup".into())
            .spawn(move || {
                let report = |message| {
                    let _ = send.send(message);
                    ctx.request_repaint();
                };
                let app = StageApp::initialize(job.render_state, job.cli, |phase| {
                    report(StartupMessage::Phase(phase));
                });
                report(StartupMessage::Ready(Box::new(app)));
            });
        match worker {
            Ok(_) => State::Loading {
                messages,
                phase: "Preparing graphics",
            },
            Err(error) => {
                tracing::error!(%error, "Could not launch Stage startup worker");
                State::Failed(format!("Could not start initialization. {error}"))
            }
        }
    }
}

impl eframe::App for StartupApp {
    fn raw_input_hook(&mut self, ctx: &egui::Context, input: &mut egui::RawInput) {
        if let State::Ready(app) = &mut self.state {
            app.raw_input_hook(ctx, input);
        }
    }

    fn on_exit(&mut self) {
        if let State::Ready(app) = &mut self.state {
            app.on_exit();
        }
    }

    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        if let State::Waiting { job, painted } = &mut self.state {
            if *painted {
                self.state = Self::start(*job.take().expect("startup has a job"), ctx.clone());
            } else {
                *painted = true;
                ctx.request_repaint();
            }
        }
        if let State::Loading { messages, phase } = &mut self.state {
            loop {
                match messages.try_recv() {
                    Ok(StartupMessage::Phase(next)) => *phase = next,
                    Ok(StartupMessage::Ready(app)) => {
                        self.state = State::Ready(app);
                        break;
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        self.state =
                            State::Failed("Stage stopped while preparing the studio.".into());
                        break;
                    }
                }
            }
        }

        match &mut self.state {
            State::Waiting { .. } => show_loading(ctx, self.theme, "Starting Stage", None),
            State::Loading { phase, .. } => show_loading(ctx, self.theme, phase, None),
            State::Failed(error) => show_loading(ctx, self.theme, "Startup failed", Some(error)),
            State::Ready(app) => app.update(ctx, frame),
        }
    }
}

fn show_loading(ctx: &egui::Context, preset: ThemePreset, phase: &str, error: Option<&str>) {
    let palette = Palette::for_preset(preset);
    theme::paint_dot_grid_backdrop(ctx, &palette);
    egui::Area::new(egui::Id::new("stage_startup"))
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .movable(false)
        .show(ctx, |ui| {
            theme::term_box(
                ui,
                palette.surface,
                palette.border_hi,
                Margin::same(24),
                |ui| {
                    ui.set_width(310.0);
                    ui.horizontal(|ui| {
                        theme::paint_stage_emblem(ui, &palette, 44.0);
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new("Stage")
                                .size(31.0)
                                .strong()
                                .color(palette.ink),
                        );
                    });
                    ui.add_space(17.0);
                    theme::term_divider(ui, &palette);
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        if error.is_none() {
                            ui.add(egui::Spinner::new().size(14.0).color(palette.focus));
                        }
                        ui.label(RichText::new(phase).color(palette.ink));
                    });
                    if let Some(error) = error {
                        ui.label(RichText::new(error).color(palette.ink_muted));
                        ui.add_space(8.0);
                        if ui.button("Close").clicked() {
                            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                        }
                    }
                },
            );
        });
}
