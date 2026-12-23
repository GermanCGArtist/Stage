use std::io::{Cursor, Read, Write};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use egui::{self, Context as EguiContext};
use reqwest::{StatusCode, blocking::Client};
use semver::Version;
use serde::Deserialize;
use sha2::{Digest, Sha256};

const RELEASES: &str = "https://github.com/GermanCGArtist/Stage/releases";
const LATEST: &str = "https://api.github.com/repos/GermanCGArtist/Stage/releases/latest";
const MAX_METADATA: u64 = 2 * 1024 * 1024;
const MAX_PACKAGE: u64 = 192 * 1024 * 1024;

#[derive(Deserialize)]
struct Release {
    tag_name: String,
    draft: bool,
    prerelease: bool,
    assets: Vec<ReleaseAsset>,
}

#[derive(Deserialize)]
struct ReleaseAsset {
    name: String,
    size: u64,
    digest: Option<String>,
}

#[derive(Clone, Debug)]
struct AvailableUpdate {
    version: Version,
    url: String,
    size: u64,
    sha256: String,
}

enum CheckResult {
    Current,
    NoRelease,
    Available(AvailableUpdate),
}

enum State {
    Idle,
    Checking,
    Current,
    NoRelease,
    Available(AvailableUpdate),
    Installing,
    Installed,
    Failed(String),
}

pub struct Updater {
    pub open: bool,
    state: State,
    worker: Option<Receiver<State>>,
}

impl Default for Updater {
    fn default() -> Self {
        Self {
            open: false,
            state: State::Idle,
            worker: None,
        }
    }
}

impl Updater {
    pub fn available(&self) -> bool {
        matches!(self.state, State::Available(_))
    }

    pub fn auto_check(&mut self, ctx: &EguiContext) {
        if matches!(self.state, State::Idle) {
            self.check(ctx);
        }
    }

    fn check(&mut self, ctx: &EguiContext) {
        self.start(ctx, State::Checking, || match check_release()? {
            CheckResult::Current => Ok(State::Current),
            CheckResult::NoRelease => Ok(State::NoRelease),
            CheckResult::Available(update) => Ok(State::Available(update)),
        });
    }

    fn start(
        &mut self,
        ctx: &EguiContext,
        busy: State,
        task: impl FnOnce() -> Result<State> + Send + 'static,
    ) {
        let (sender, receiver) = mpsc::channel();
        let ctx = ctx.clone();
        match std::thread::Builder::new()
            .name("stage-update".into())
            .spawn(move || {
                let result = task().unwrap_or_else(|error| {
                    tracing::warn!("Update failed: {error:#}");
                    State::Failed(format!("{error:#}"))
                });
                let _ = sender.send(result);
                ctx.request_repaint();
            }) {
            Ok(_) => {
                self.worker = Some(receiver);
                self.state = busy;
            }
            Err(error) => self.state = State::Failed(format!("Could not start updater: {error}")),
        }
    }

    pub fn show(&mut self, ctx: &EguiContext) {
        if let Some(worker) = &self.worker {
            match worker.try_recv() {
                Ok(result) => {
                    self.state = result;
                    self.worker = None;
                }
                Err(TryRecvError::Disconnected) => {
                    self.state = State::Failed("The update worker stopped.".into());
                    self.worker = None;
                }
                Err(TryRecvError::Empty) => {}
            }
        }
        if !self.open {
            return;
        }

        let mut open = self.open;
        egui::Window::new("Stage updates")
            .open(&mut open)
            .collapsible(false)
            .show(ctx, |ui| {
                ui.label(format!("Installed version {}", env!("CARGO_PKG_VERSION")));
                match &self.state {
                    State::Idle => {}
                    State::Checking => {
                        ui.label("Checking GitHub for updates…");
                    }
                    State::Current => {
                        ui.label("Stage is up to date.");
                    }
                    State::NoRelease => {
                        ui.label("Stage has no published release yet.");
                    }
                    State::Available(update) => {
                        ui.label(format!("Stage {} is available.", update.version));
                        if ui.button("Download and install").clicked() {
                            let update = update.clone();
                            self.start(ctx, State::Installing, move || {
                                install_update(&update)?;
                                Ok(State::Installed)
                            });
                        }
                    }
                    State::Installing => {
                        ui.label("Downloading and verifying the update…");
                    }
                    State::Installed => {
                        ui.label("Update installed. Save your project and restart Stage.");
                    }
                    State::Failed(message) => {
                        ui.label(message);
                    }
                }
                if self.worker.is_none()
                    && !matches!(self.state, State::Installed | State::Available(_))
                    && ui.button("Check for updates").clicked()
                {
                    self.check(ctx);
                }
                ui.hyperlink_to("GitHub releases", RELEASES);
            });
        self.open = open;
    }
}

fn client() -> Result<Client> {
    Ok(Client::builder()
        .user_agent(concat!("Stage/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(120))
        .https_only(true)
        .build()?)
}

fn github_token() -> Option<String> {
    std::env::var("STAGE_GITHUB_TOKEN")
        .or_else(|_| std::env::var("GITHUB_TOKEN"))
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

fn check_release() -> Result<CheckResult> {
    let mut request = client()?
        .get(LATEST)
        .header("Accept", "application/vnd.github+json");
    if let Some(token) = github_token() {
        request = request.bearer_auth(token);
    }
    let response = request
        .send()
        .context("Could not check for Stage updates")?;
    if response.status() == StatusCode::NOT_FOUND {
        return Ok(CheckResult::NoRelease);
    }
    let mut bytes = Vec::new();
    response
        .error_for_status()?
        .take(MAX_METADATA + 1)
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= MAX_METADATA,
        "GitHub release metadata is too large"
    );
    let release =
        serde_json::from_slice::<Release>(&bytes).context("Invalid GitHub release metadata")?;
    let current = Version::parse(env!("CARGO_PKG_VERSION"))?;
    Ok(
        match select_update(
            release,
            &current,
            std::env::consts::OS,
            std::env::consts::ARCH,
        )? {
            Some(update) => CheckResult::Available(update),
            None => CheckResult::Current,
        },
    )
}

fn select_update(
    release: Release,
    current: &Version,
    os: &str,
    arch: &str,
) -> Result<Option<AvailableUpdate>> {
    let version = Version::parse(
        release
            .tag_name
            .strip_prefix('v')
            .context("Invalid Stage release tag")?,
    )?;
    if release.draft || release.prerelease || !version.pre.is_empty() || &version <= current {
        return Ok(None);
    }
    let name = format!("Stage-{os}-{arch}.zip");
    let asset = release
        .assets
        .iter()
        .find(|asset| asset.name == name)
        .with_context(|| format!("Stage {version} has no build for {os} {arch}"))?;
    let sha256 = asset
        .digest
        .as_deref()
        .and_then(|digest| digest.strip_prefix("sha256:"))
        .filter(|value| value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit()))
        .context("GitHub did not provide a valid SHA-256 digest for this build")?;
    ensure!(
        (1..=MAX_PACKAGE).contains(&asset.size),
        "Invalid Stage download size"
    );
    Ok(Some(AvailableUpdate {
        version,
        url: format!("{RELEASES}/download/{}/{name}", release.tag_name),
        size: asset.size,
        sha256: sha256.to_owned(),
    }))
}

fn install_update(update: &AvailableUpdate) -> Result<()> {
    let response = client()?.get(&update.url).send()?.error_for_status()?;
    let mut bytes = Vec::with_capacity(update.size as usize);
    response.take(update.size + 1).read_to_end(&mut bytes)?;
    verify_download(&bytes, update)?;
    let mut archive =
        zip::ZipArchive::new(Cursor::new(bytes)).context("Invalid Stage ZIP package")?;
    let executable = match std::env::consts::OS {
        "windows" => "stage.exe",
        "macos" => "Stage.app/Contents/MacOS/stage",
        "linux" => "stage",
        other => bail!("Automatic installation is unavailable on {other}"),
    };
    // Read one fixed archive member. No ZIP paths are extracted to disk.
    let entry = archive
        .by_name(executable)
        .context("The Stage executable is missing from the package")?;
    let size = entry.size();
    ensure!(
        entry.is_file() && (1..=MAX_PACKAGE).contains(&size),
        "Invalid executable in update"
    );
    let mut staged = tempfile::NamedTempFile::new()?;
    let copied = std::io::copy(&mut entry.take(size + 1), &mut staged)?;
    ensure!(copied == size, "Incomplete Stage executable");
    staged.flush()?;
    staged.as_file().sync_all()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        staged
            .as_file()
            .set_permissions(std::fs::Permissions::from_mode(0o755))?;
    }
    // Close the writing handle before replacement so it can also be opened on Windows.
    let staged = staged.into_temp_path();
    self_replace::self_replace(&staged).context(
        "Could not replace the Stage executable. Extract the release ZIP to a writable folder",
    )?;
    Ok(())
}

fn verify_download(bytes: &[u8], update: &AvailableUpdate) -> Result<()> {
    ensure!(
        bytes.len() as u64 == update.size,
        "Stage download size did not match GitHub"
    );
    let actual = format!("{:x}", Sha256::digest(bytes));
    ensure!(
        actual.eq_ignore_ascii_case(&update.sha256),
        "Stage download did not match GitHub's SHA-256 digest"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_only_newer_verified_releases_for_this_platform() {
        let data = b"pretend Stage build";
        let release = || Release {
            tag_name: "v0.3.0".into(),
            draft: false,
            prerelease: false,
            assets: vec![ReleaseAsset {
                name: "Stage-windows-x86_64.zip".into(),
                size: data.len() as u64,
                digest: Some(format!("sha256:{:x}", Sha256::digest(data))),
            }],
        };
        let current = Version::new(0, 2, 0);
        assert!(select_update(release(), &current, "linux", "x86_64").is_err());
        assert!(
            select_update(release(), &Version::new(0, 3, 0), "windows", "x86_64")
                .unwrap()
                .is_none()
        );
        let update = select_update(release(), &current, "windows", "x86_64")
            .unwrap()
            .unwrap();
        assert!(update.url.ends_with("/v0.3.0/Stage-windows-x86_64.zip"));
        assert!(verify_download(data, &update).is_ok());
        let mut corrupted = data.to_vec();
        corrupted[0] ^= 1;
        assert!(verify_download(&corrupted, &update).is_err());
    }
}
