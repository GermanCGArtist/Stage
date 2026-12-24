//! Which parts of a project changed, as paths like `camera_tracks/cam_01/keyframes/key_2/fov_deg`.

use std::collections::BTreeSet;

use serde_json::Value;

/// Lists whose order the user controls. Others are sorted by time.
const ORDERED: [&str; 3] = ["clips", "camera_tracks", "resource_packs"];

pub(crate) fn changed_paths(old: &Value, new: &Value) -> BTreeSet<String> {
    let mut paths = BTreeSet::new();
    compare("", old, new, &mut paths);
    paths
}

pub(crate) fn overlaps(a: &str, b: &str) -> bool {
    let within = |inner: &str, outer: &str| {
        inner
            .strip_prefix(outer)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
    };
    within(a, b) || within(b, a)
}

fn join(path: &str, part: &str) -> String {
    if path.is_empty() {
        part.to_owned()
    } else {
        format!("{path}/{part}")
    }
}

fn compare(path: &str, old: &Value, new: &Value, paths: &mut BTreeSet<String>) {
    if old == new {
        return;
    }
    match (old, new) {
        (Value::Object(a), Value::Object(b)) => {
            for (key, value) in a {
                match b.get(key) {
                    Some(other) => compare(&join(path, key), value, other, paths),
                    None => drop(paths.insert(join(path, key))),
                }
            }
            for key in b.keys().filter(|key| !a.contains_key(*key)) {
                paths.insert(join(path, key));
            }
        }
        (Value::Array(a), Value::Array(b)) => match (ids(a), ids(b)) {
            (Some(old_ids), Some(new_ids)) => {
                for (id, value) in old_ids.iter().zip(a) {
                    match new_ids.iter().position(|other| other == id) {
                        Some(index) => compare(&join(path, id), value, &b[index], paths),
                        None => drop(paths.insert(join(path, id))),
                    }
                }
                for id in new_ids.iter().filter(|id| !old_ids.contains(id)) {
                    paths.insert(join(path, id));
                }
                let kept = |ids: &[&str], others: &[&str]| -> Vec<String> {
                    ids.iter()
                        .filter(|id| others.contains(id))
                        .map(|id| (*id).to_owned())
                        .collect()
                };
                if ORDERED.contains(&path) && kept(&old_ids, &new_ids) != kept(&new_ids, &old_ids) {
                    paths.insert(join(path, "#order"));
                }
            }
            _ => drop(paths.insert(path.to_owned())),
        },
        _ => drop(paths.insert(path.to_owned())),
    }
}

/// Ids of a list of objects, or `None` when it is a plain value such as a position.
fn ids(items: &[Value]) -> Option<Vec<&str>> {
    let ids: Vec<&str> = items
        .iter()
        .map(|item| item.get("id")?.as_str())
        .collect::<Option<_>>()?;
    let unique: BTreeSet<&&str> = ids.iter().collect();
    (unique.len() == ids.len()).then_some(ids)
}
