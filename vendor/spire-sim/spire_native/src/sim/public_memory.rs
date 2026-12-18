use serde_json::{json, Value};
use std::collections::HashMap;

pub struct MemoryView {
    pub memory: Vec<Value>,
    pub relations: Vec<Value>,
}

pub fn memory_view(snapshot: &Value, uid_refs: &HashMap<u64, String>) -> MemoryView {
    let memory = snapshot["memory"].as_array().cloned().unwrap_or_default();
    let known = snapshot
        .get("known_draw")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    project(memory, known, uid_refs)
}

pub(super) fn project(
    mut memory: Vec<Value>,
    known: Vec<Value>,
    uid_refs: &HashMap<u64, String>,
) -> MemoryView {
    let mut relations = Vec::new();
    let mut previous: Option<String> = None;
    let mut order = 0usize;
    for placement in known {
        let Some(uid) = placement["uid"].as_u64() else {
            continue;
        };
        let Some(reference) = uid_refs.get(&uid) else {
            continue;
        };
        let Value::Object(mut row) = placement else {
            unreachable!()
        };
        row.remove("uid");
        row.insert("owner_ref".into(), json!(reference));
        row.insert("draw_order".into(), json!(order));
        memory.push(Value::Object(row));
        if let Some(prev) = &previous {
            relations.push(json!({
                "source": prev,
                "target": reference,
                "role": "known_draw_before"
            }));
        }
        previous = Some(reference.clone());
        order += 1;
    }
    MemoryView { memory, relations }
}
