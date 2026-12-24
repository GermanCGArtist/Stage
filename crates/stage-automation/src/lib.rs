//! Lets agents and scripts inspect and edit a Stage project, capture previews and queue exports.
//!
//! The same requests work on the project that is open in the editor, including edits that are not
//! saved, and on a project file without any window. [`host`] answers them for whatever implements
//! [`host::Host`]. The editor does so behind a [`server::Server`] on this computer, and
//! [`headless::Headless`] for a file. [`client::Session`] picks one of the two and is what the
//! `stage-mcp` program and the Python SDK talk to.

pub mod client;
pub mod commands;
pub mod headless;
pub mod host;
pub mod protocol;
pub mod server;
