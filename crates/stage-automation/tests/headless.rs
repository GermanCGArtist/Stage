//! A project file that is edited without the editor.

use std::io::Write as _;
use std::net::TcpStream;

use serde_json::{Value, json};
use stage_automation::client::Session;
use stage_automation::protocol::Code;
use stage_automation::server::{Descriptor, Server};
use stage_session::render_queue::RenderQueue;
use stage_types::StageProject;

/// The queue of a test is empty and gone afterwards.
fn queue() -> RenderQueue {
    let root = std::env::temp_dir().join(format!("stage-headless-test-{}", std::process::id()));
    let mut queue = RenderQueue::open_at(&root, "test");
    queue.set_paused(true);
    queue
}

fn start() -> (tempfile::TempDir, std::path::PathBuf, Session) {
    let folder = tempfile::tempdir().unwrap();
    let file = folder.path().join("demo.stage.json");
    StageProject::demo_citadel().save_to_file(&file).unwrap();
    let session = Session::with_queue(folder.path().join("sessions"), queue);
    (folder, file, session)
}

#[test]
fn a_file_is_edited_in_memory_until_it_is_saved() {
    let (folder, file, mut session) = start();
    let error = session.call("project_info", Value::Null).unwrap_err();
    assert_eq!(error.code, Code::NotConnected);

    let info = session.call("open_file", json!({ "path": file })).unwrap();
    assert_eq!(info["live"], false);
    assert_eq!(info["unsaved_changes"], false);
    let before = std::fs::read(&file).unwrap();
    let key = json!({ "label": "raise", "commands": [
        { "type": "set_keyframe", "camera": "cam_01", "time_secs": 3, "position": [5, 90, 5] }
    ]});
    let applied = session.call("edit_project", key.clone()).unwrap();
    assert_eq!(applied["results"][0]["camera"], "cam_01");
    // Its own edit is not a conflict.
    session.call("edit_project", key).unwrap();
    let info = session.call("project_info", Value::Null).unwrap();
    assert_eq!(info["undo"], "raise");
    assert_eq!(info["unsaved_changes"], true);
    assert_eq!(std::fs::read(&file).unwrap(), before);

    let refused = session
        .call("open_file", json!({ "path": file }))
        .unwrap_err();
    assert_eq!(refused.code, Code::Conflict);
    session.call("save_project", Value::Null).unwrap();
    let saved = StageProject::load_from_file(&file).unwrap();
    assert!(
        saved.camera_tracks[0]
            .keyframes
            .iter()
            .any(|key| key.time_secs == 3.0)
    );
    session.call("open_file", json!({ "path": file })).unwrap();

    // Work of others on the disk is not replaced by accident.
    let mut other = saved;
    other.name = "Changed elsewhere".into();
    other.save_to_file(&file).unwrap();
    let refused = session.call("save_project", Value::Null).unwrap_err();
    assert_eq!(refused.code, Code::Conflict);
    let copy = folder.path().join("copy.stage.json");
    session
        .call("save_project", json!({ "path": copy }))
        .unwrap();
    let refused = session
        .call("save_project", json!({ "path": file }))
        .unwrap_err();
    assert_eq!(refused.code, Code::Conflict);
    let odd = json!({ "path": folder.path().join("notes.txt") });
    assert_eq!(
        session.call("save_project", odd).unwrap_err().code,
        Code::InvalidRequest
    );
}

#[test]
fn parts_mistakes_and_the_queue_are_reported() {
    let (folder, file, mut session) = start();
    session.open(&file).unwrap();
    let part = session
        .call("get_project", json!({ "parts": ["export"] }))
        .unwrap();
    assert_eq!(part["project"].as_object().unwrap().len(), 1);
    let wrong = session
        .call("get_project", json!({ "parts": ["exports"] }))
        .unwrap_err();
    assert!(wrong.message.contains("export"), "{wrong}");
    let bad = json!({ "commands": [
        { "type": "rename_project", "name": "No" },
        { "type": "remove_camera", "camera": "nobody" },
    ]});
    let wrong = session.call("edit_project", bad).unwrap_err();
    assert_eq!(
        (wrong.code, &wrong.data["command"]),
        (Code::InvalidEdit, &json!(1))
    );
    let info = session.call("project_info", Value::Null).unwrap();
    assert_ne!(info["name"], "No");
    let wrong = session
        .call("render_preview", json!({ "time_secs": -1 }))
        .unwrap_err();
    assert_eq!(wrong.code, Code::InvalidRequest);
    assert_eq!(
        session.call("nonsense", Value::Null).unwrap_err().code,
        Code::InvalidRequest
    );

    let output = folder.path().join("video.mp4");
    let added = session
        .call("queue_add", json!({ "output_path": output }))
        .unwrap();
    assert_eq!(added["paused"], true);
    let job = added["job"]["id"].clone();
    session.call("queue_cancel", json!({ "job": job })).unwrap();
    let list = session.call("queue_list", Value::Null).unwrap();
    assert_eq!(list["jobs"][0]["state"], "cancelled");
    let list = session.call("queue_remove", json!({ "job": job })).unwrap();
    assert_eq!(list["jobs"], json!([]));
    let missing = session
        .call("queue_restart", json!({ "job": job }))
        .unwrap_err();
    assert_eq!(missing.code, Code::NotFound);
}

#[test]
fn a_program_without_the_token_is_turned_away() {
    use std::io::Read as _;
    let folder = tempfile::tempdir().unwrap();
    let server = Server::start(folder.path(), || {}).unwrap();
    let file = folder.path().join(format!("{}.json", std::process::id()));
    let descriptor: Descriptor = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    for greeting in [
        "POST / HTTP/1.1\n".to_owned(),
        json!({ "token": "0".repeat(64), "version": 1 }).to_string() + "\n",
    ] {
        let mut stream = TcpStream::connect(("127.0.0.1", descriptor.port)).unwrap();
        stream.write_all(greeting.as_bytes()).unwrap();
        let mut answer = Vec::new();
        let _ = stream.read_to_end(&mut answer);
        assert!(answer.is_empty());
    }
    assert_eq!(server.clients(), 0);
    drop(server);
    assert!(!file.exists());
    // The listening thread closes the port when it wakes up, which can be a moment later.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while TcpStream::connect(("127.0.0.1", descriptor.port)).is_ok() {
        assert!(std::time::Instant::now() < deadline, "the port stays open");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}
