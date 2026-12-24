//! The part of the Model Context Protocol that a server with tools needs.

use serde_json::{Value, json};
use stage_automation::client::Session;

use crate::tools;

/// Newest first.
const VERSIONS: [&str; 4] = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];

const INSTRUCTIONS: &str = "\
Stage turns Minecraft replays into videos. These tools work on the project that is open in the \
Stage editor, including edits that are not saved, or on a project file without the editor \
(open_file). Start with project_info. Put changes that belong together into one edit_project call: \
they become one undo step. An edit that touches something the user changed since you last read the \
project fails with a conflict and their change stays; read the project again and decide anew. Look \
at the result with render_preview. queue_add renders the video in the background from a copy of the \
project; follow it with queue_list. Save only when the user wants that.";

fn error(id: &Value, code: i32, message: impl Into<String>) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message.into() } })
}

/// `None` for notifications, which get no answer.
pub fn answer(session: &mut Session, line: &str) -> Option<Value> {
    let message: Value = match serde_json::from_str(line) {
        Ok(message) => message,
        Err(problem) => return Some(error(&Value::Null, -32700, problem.to_string())),
    };
    let Some(method) = message["method"].as_str() else {
        // An answer to a request this server never sends, or nonsense.
        let id = &message["id"];
        let is_answer = message.get("result").or(message.get("error")).is_some();
        return (!is_answer).then(|| error(id, -32600, "the message has no method"));
    };
    let id = message.get("id")?;
    let params = &message["params"];
    let result = match method {
        "initialize" => {
            let wanted = params["protocolVersion"].as_str().unwrap_or_default();
            let version = VERSIONS
                .iter()
                .find(|version| **version == wanted)
                .unwrap_or(&VERSIONS[0]);
            json!({
                "protocolVersion": version,
                "capabilities": { "tools": {} },
                "serverInfo": { "name": "stage", "version": env!("CARGO_PKG_VERSION") },
                "instructions": INSTRUCTIONS,
            })
        }
        "ping" => json!({}),
        "tools/list" => json!({ "tools": tools::list() }),
        "tools/call" => {
            let name = params["name"].as_str().unwrap_or_default();
            if !tools::exists(name) {
                return Some(error(id, -32602, format!("there is no tool {name}")));
            }
            let arguments = params.get("arguments").cloned().unwrap_or_default();
            tool_result(session.call(name, arguments))
        }
        _ => return Some(error(id, -32601, format!("there is no method {method}"))),
    };
    Some(json!({ "jsonrpc": "2.0", "id": id, "result": result }))
}

fn tool_result(result: Result<Value, stage_automation::protocol::Failure>) -> Value {
    let text = |value: &Value| json!({ "type": "text", "text": value.to_string() });
    match result {
        Ok(mut value) => {
            let mut content = Vec::new();
            // Pictures are shown to the model instead of being listed as text.
            if let Some(png) = value
                .as_object_mut()
                .and_then(|value| value.remove("png_base64"))
            {
                content.push(json!({ "type": "image", "data": png, "mimeType": "image/png" }));
            }
            content.push(text(&value));
            json!({ "content": content, "structuredContent": value, "isError": false })
        }
        // The model has to see why it failed, so this is not a protocol error.
        Err(failure) => json!({ "content": [text(&json!(failure))], "isError": true }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ask(message: &Value) -> Option<Value> {
        let folder = std::env::temp_dir().join("stage-mcp-test-without-editors");
        answer(&mut Session::new(folder), &message.to_string())
    }

    #[test]
    fn a_client_can_introduce_itself_and_list_the_tools() {
        let hello = ask(&json!({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": { "protocolVersion": "2025-03-26", "capabilities": {} }
        }))
        .unwrap();
        assert_eq!(hello["result"]["protocolVersion"], "2025-03-26");
        let newer = ask(&json!({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": { "protocolVersion": "2099-01-01" }
        }))
        .unwrap();
        assert_eq!(newer["result"]["protocolVersion"], VERSIONS[0]);
        let ready = json!({ "jsonrpc": "2.0", "method": "notifications/initialized" });
        assert_eq!(ask(&ready), None);

        let list = ask(&json!({ "jsonrpc": "2.0", "id": "x", "method": "tools/list" })).unwrap();
        assert_eq!(list["id"], "x");
        for tool in list["result"]["tools"].as_array().unwrap() {
            assert!(tool["description"].as_str().is_some_and(|d| !d.is_empty()));
            assert_eq!(tool["inputSchema"]["type"], "object");
        }
    }

    #[test]
    fn failures_reach_the_model_and_mistakes_reach_the_client() {
        let call = |name: &str| {
            ask(&json!({
                "jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": { "name": name }
            }))
            .unwrap()
        };
        let failed = call("project_info");
        assert_eq!(failed["result"]["isError"], true);
        let text = failed["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("not_connected"), "{text}");
        assert_eq!(call("wrong")["error"]["code"], -32602);
        let unknown = ask(&json!({ "jsonrpc": "2.0", "id": 3, "method": "wrong" })).unwrap();
        assert_eq!(unknown["error"]["code"], -32601);
        assert_eq!(ask(&json!({ "id": 3, "result": {} })), None);
    }
}
