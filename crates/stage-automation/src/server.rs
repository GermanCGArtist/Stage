//! Accepts connections from programs of the same user while the editor is open.
//!
//! The server listens on this computer only. Clients find the port and a secret token in a file
//! in the user's Stage folder, so another user or a web page cannot connect.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, unbounded};
use serde::{Deserialize, Serialize};
use serde_json::json;
use stage_edit::Author;

use crate::host::{Call, Pending};
use crate::protocol::{Code, Failure, Hello, Outcome, Request, Response, VERSION};

const MAX_CLIENTS: usize = 16;
/// How long the two sides wait for each other's greeting.
pub(crate) const GREETING: Duration = Duration::from_secs(3);
/// How long the editor may be blocked, for example by a file dialog.
const START: Duration = Duration::from_secs(20);

/// What a client needs to connect. Stored as `sessions/<pid>.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Descriptor {
    pub pid: u32,
    pub port: u16,
    pub token: String,
    pub version: u32,
}

/// The folder with one descriptor per open editor.
pub fn sessions_folder() -> Option<PathBuf> {
    stage_types::paths::config_dir().map(|dir| dir.join("sessions"))
}

type Clients = Arc<Mutex<HashMap<Author, TcpStream>>>;

struct Shared {
    token: String,
    calls: Sender<Call>,
    wake: Box<dyn Fn() + Send + Sync>,
    stopped: AtomicBool,
    clients: Clients,
}

pub struct Server {
    calls: Receiver<Call>,
    shared: Arc<Shared>,
    address: SocketAddr,
    file: PathBuf,
}

fn new_token() -> Result<String> {
    let mut bytes = [0_u8; 32];
    getrandom::fill(&mut bytes).map_err(|error| anyhow::anyhow!("no random numbers: {error}"))?;
    Ok(bytes.iter().map(|byte| format!("{byte:02x}")).collect())
}

/// Takes the same time wherever the first difference is.
fn same_token(a: &str, b: &str) -> bool {
    a.len() == b.len()
        && a.bytes()
            .zip(b.bytes())
            .fold(0, |sum, (a, b)| sum | (a ^ b))
            == 0
}

fn private_folder(folder: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(folder)?;
    // On Windows the folder is in the user's profile, which others cannot read.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(folder, std::fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

impl Server {
    /// `wake` is called whenever [`Self::next_call`] has something new.
    pub fn start(folder: &Path, wake: impl Fn() + Send + Sync + 'static) -> Result<Self> {
        private_folder(folder).with_context(|| format!("Cannot use {}", folder.display()))?;
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
        let address = listener.local_addr()?;
        let (send, calls) = unbounded();
        let shared = Arc::new(Shared {
            token: new_token()?,
            calls: send,
            wake: Box::new(wake),
            stopped: AtomicBool::new(false),
            clients: Clients::default(),
        });
        let pid = std::process::id();
        let descriptor = Descriptor {
            pid,
            port: address.port(),
            token: shared.token.clone(),
            version: VERSION,
        };
        let file = folder.join(format!("{pid}.json"));
        let accepting = Arc::clone(&shared);
        std::thread::Builder::new()
            .name("stage-automation".into())
            .spawn(move || accept(&listener, &accepting))?;
        let server = Self {
            calls,
            shared,
            address,
            file,
        };
        stage_types::paths::write_atomic(&server.file, &serde_json::to_vec(&descriptor)?)?;
        remove_stale(folder);
        Ok(server)
    }

    pub fn next_call(&self) -> Option<Call> {
        self.calls.try_recv().ok()
    }

    pub fn clients(&self) -> usize {
        lock(&self.shared.clients).len()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.file);
        self.shared.stopped.store(true, Ordering::Release);
        for client in lock(&self.shared.clients).values() {
            let _ = client.shutdown(Shutdown::Both);
        }
        // Wakes the listener so that it sees the flag.
        let _ = TcpStream::connect_timeout(&self.address, Duration::from_millis(200));
    }
}

fn lock(clients: &Clients) -> std::sync::MutexGuard<'_, HashMap<Author, TcpStream>> {
    clients.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Removes descriptors of editors that ended without cleaning up.
fn remove_stale(folder: &Path) {
    for entry in std::fs::read_dir(folder).into_iter().flatten().flatten() {
        let path = entry.path();
        let Some(descriptor) = read_descriptor(&path) else {
            continue;
        };
        if descriptor.pid != std::process::id() && open_port(descriptor.port).is_err() {
            let _ = std::fs::remove_file(path);
        }
    }
}

pub(crate) fn read_descriptor(path: &Path) -> Option<Descriptor> {
    if path.extension()? != "json" {
        return None;
    }
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

pub(crate) fn open_port(port: u16) -> std::io::Result<TcpStream> {
    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    TcpStream::connect_timeout(&address, Duration::from_millis(500))
}

fn accept(listener: &TcpListener, shared: &Arc<Shared>) {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    for stream in listener.incoming() {
        if shared.stopped.load(Ordering::Acquire) {
            return;
        }
        let Ok(stream) = stream else {
            continue;
        };
        let author = NEXT.fetch_add(1, Ordering::Relaxed);
        let shared = Arc::clone(shared);
        let _ = std::thread::Builder::new()
            .name("stage-automation-client".into())
            .spawn(move || {
                if let Err(error) = serve(stream, author, &shared) {
                    tracing::debug!("Automation client {author}: {error:#}");
                }
                lock(&shared.clients).remove(&author);
                (shared.wake)();
            });
    }
}

pub(crate) fn read_line(reader: &mut impl BufRead, limit: u64) -> Result<Option<Vec<u8>>> {
    let mut line = Vec::new();
    reader.take(limit).read_until(b'\n', &mut line)?;
    if line.is_empty() {
        return Ok(None);
    }
    if line.last() != Some(&b'\n') {
        bail!("a line is incomplete or too long");
    }
    Ok(Some(line))
}

pub(crate) fn write_line(stream: &mut impl Write, value: &impl Serialize) -> Result<()> {
    let mut line = serde_json::to_vec(value)?;
    line.push(b'\n');
    stream.write_all(&line)?;
    stream.flush()?;
    Ok(())
}

fn serve(mut stream: TcpStream, author: Author, shared: &Shared) -> Result<()> {
    stream.set_nodelay(true)?;
    let mut reader = BufReader::new(stream.try_clone()?);
    // On Windows a clone has a timeout of its own, so it is set where it is used.
    reader.get_ref().set_read_timeout(Some(GREETING))?;
    // Strangers get no answer at all.
    let hello = read_line(&mut reader, 4096)?.context("no greeting")?;
    let hello: Hello = serde_json::from_slice(&hello)?;
    if !same_token(&hello.token, &shared.token) {
        bail!("wrong token");
    }
    if hello.version != VERSION {
        write_line(&mut stream, &json!({ "ok": false, "version": VERSION }))?;
        bail!("version {} is not supported", hello.version);
    }
    {
        let mut clients = lock(&shared.clients);
        if clients.len() >= MAX_CLIENTS || shared.stopped.load(Ordering::Acquire) {
            bail!("no more connections");
        }
        clients.insert(author, stream.try_clone()?);
    }
    reader.get_ref().set_read_timeout(None)?;
    write_line(&mut stream, &json!({ "ok": true, "version": VERSION }))?;
    (shared.wake)();

    while let Some(line) = read_line(&mut reader, 16 * 1024 * 1024)? {
        let request: Request = serde_json::from_slice(&line)?;
        let id = request.id;
        let (call, pending) = Call::new(author, request);
        if shared.calls.send(call).is_err() {
            break;
        }
        (shared.wake)();
        write_line(&mut stream, &wait(&pending, id))?;
    }
    Ok(())
}

fn wait(pending: &Pending, id: u64) -> Response {
    let mut reply = pending.reply.recv_timeout(START);
    if matches!(reply, Err(RecvTimeoutError::Timeout)) && !pending.withdraw() {
        // It is being worked on, which can take long for a large scene.
        reply = pending
            .reply
            .recv()
            .map_err(|_| RecvTimeoutError::Disconnected);
    }
    reply.unwrap_or_else(|error| Response {
        id,
        outcome: Outcome::Error(match error {
            RecvTimeoutError::Timeout => Failure::new(
                Code::Busy,
                "the editor did not respond and nothing was done. It may be waiting in a dialog",
            ),
            RecvTimeoutError::Disconnected => {
                Failure::new(Code::Failed, "the editor dropped the request")
            }
        }),
    })
}
