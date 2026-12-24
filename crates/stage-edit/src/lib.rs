//! Edits to a Stage project that the editor, the MCP server and the Python SDK share.
//!
//! An [`EditGroup`] is applied as a whole or not at all, and is one undo step. [`History`] keeps
//! the undo steps and remembers which parts of the project changed at which revision, so that an
//! edit based on an older revision can be refused instead of overwriting newer work.

mod command;
mod diff;
mod history;

pub use command::{CameraSpec, CommandError, EditCommand, KeySpec, KeyValues, Section, Selected};
pub use history::{Applied, Author, EditError, EditGroup, History, USER, changes};
