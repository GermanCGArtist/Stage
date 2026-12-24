//! Requests and answers, one JSON object per line.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Changes when old and new programs stop understanding each other.
pub const VERSION: u32 = 1;
/// Longest accepted line. Previews are the largest answers.
pub const MAX_LINE: u64 = 128 * 1024 * 1024;

/// The first line of a live connection.
#[derive(Debug, Serialize, Deserialize)]
pub struct Hello {
    pub token: String,
    pub version: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Request {
    pub id: u64,
    pub method: String,
    #[serde(default)]
    pub params: Value,
    /// The `project_id` the request is meant for. Only `project_info` works without it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Response {
    pub id: u64,
    #[serde(flatten)]
    pub outcome: Outcome,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Result(Value),
    Error(Failure),
}

impl From<Result<Value, Failure>> for Outcome {
    fn from(result: Result<Value, Failure>) -> Self {
        match result {
            Ok(value) => Self::Result(value),
            Err(failure) => Self::Error(failure),
        }
    }
}

impl Outcome {
    pub fn into_result(self) -> Result<Value, Failure> {
        match self {
            Self::Result(value) => Ok(value),
            Self::Error(failure) => Err(failure),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Code {
    /// Unknown method or parameters that do not fit.
    InvalidRequest,
    /// A command that cannot be applied to this project.
    InvalidEdit,
    /// Somebody else changed the same part. Their change was kept.
    Conflict,
    /// The editor shows another project than the one the client worked with.
    ProjectChanged,
    NotFound,
    Busy,
    /// No editor is open that allows connections, and no file was opened either.
    NotConnected,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Failure {
    pub code: Code,
    pub message: String,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub data: Value,
}

impl Failure {
    pub fn new(code: Code, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            data: Value::Null,
        }
    }

    pub fn failed(error: impl std::fmt::Display) -> Self {
        Self::new(Code::Failed, format!("{error:#}"))
    }
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Failure {}
